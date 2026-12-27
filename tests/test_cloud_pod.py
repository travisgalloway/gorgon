"""Unit tests for RunPod cloud pod management utility and lifecycle tracking (#354).

Covers:
  - Hardware template presets and registry integrity
  - Configuration loading, precedence hierarchy, and SSH key discovery
  - Lifecycle tracking persistence and activity heartbeat recording
  - Limit evaluation (hard budget cap, max runtime, and idle timeout)
  - Mocked RunPod GraphQL API requests and mutations
  - Mocked RunPod REST API requests and error handling
  - Automated lifecycle watcher loop and termination/stop enforcement
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import pytest

# Add repo root to path for test imports
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cloud_pod import (
    DEFAULT_TRACKER_FILE,
    POD_TEMPLATES,
    LifecycleTracker,
    RunPodClient,
    evaluate_limits,
    get_ssh_key,
    load_env,
    main,
    watch_pod,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Pod Templates
# ─────────────────────────────────────────────────────────────────────────────


def test_pod_templates_registry() -> None:
    """Verify all formal pod templates exist and have valid hardware specs."""
    expected_templates = {
        "rtx4090",
        "a40",
        "l40s",
        "a100-pcie",
        "a100-sxm4",
        "h100-sxm",
        "4x-a40",
        "4x-a100-sxm4",
        "8x-a100-sxm4",
        "4x-h100-sxm",
        "8x-h100-sxm",
    }
    assert set(POD_TEMPLATES.keys()) == expected_templates

    for key, tmpl in POD_TEMPLATES.items():
        assert tmpl["name"] == key
        assert tmpl["gpu"]
        assert isinstance(tmpl["gpu_count"], int) and tmpl["gpu_count"] >= 1
        assert "pytorch:" in tmpl["image"]
        assert tmpl["cuda_version"] == "12.4"
        assert tmpl["disk_gb"] >= 50
        assert tmpl["volume_gb"] == 0  # Standalone pods default to volume 0
        assert tmpl["cloud_type"] in ("ALL", "COMMUNITY", "SECURE")
        assert tmpl["approx_hourly_cost"] > 0.0
        assert tmpl["description"]


def test_templates_cli_output(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify templates subcommand prints formatted table and valid JSON."""
    with mock.patch("sys.argv", ["cloud_pod.py", "templates"]):
        main()
    captured = capsys.readouterr()
    assert "Template" in captured.out
    assert "rtx4090" in captured.out
    assert "a100-sxm4" in captured.out

    with mock.patch("sys.argv", ["cloud_pod.py", "templates", "--json"]):
        main()
    captured_json = capsys.readouterr()
    data = json.loads(captured_json.out)
    assert "rtx4090" in data
    assert data["rtx4090"]["approx_hourly_cost"] == 0.44


# ─────────────────────────────────────────────────────────────────────────────
# 2. Configuration & Environment Precedence
# ─────────────────────────────────────────────────────────────────────────────


def test_load_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify load_env reads .env and respects existing os.environ."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "RUNPOD_API_KEY=test_key_env\nRUNPOD_MAX_BUDGET_USD=15.0\n# comment\n",
        encoding="utf-8",
    )

    with mock.patch("scripts.cloud_pod.REPO_ROOT", tmp_path):
        monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
        monkeypatch.delenv("RUNPOD_MAX_BUDGET_USD", raising=False)
        env = load_env()
        assert env["RUNPOD_API_KEY"] == "test_key_env"
        assert env["RUNPOD_MAX_BUDGET_USD"] == "15.0"


def test_get_ssh_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_ssh_key honors RUNPOD_SSH_KEY override."""
    monkeypatch.setenv("RUNPOD_SSH_KEY", "ssh-ed25519 AAAAB3NzaC1yc2E test-key")
    assert get_ssh_key() == "ssh-ed25519 AAAAB3NzaC1yc2E test-key"


def test_get_ssh_key_from_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify get_ssh_key reads from ~/.ssh when env is unset."""
    monkeypatch.delenv("RUNPOD_SSH_KEY", raising=False)
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    key_file = ssh_dir / "id_ed25519.pub"
    key_file.write_text("ssh-ed25519 AAAAC3NzaC1yc2E file-key\n", encoding="utf-8")

    with mock.patch("pathlib.Path.home", return_value=tmp_path):
        assert get_ssh_key() == "ssh-ed25519 AAAAC3NzaC1yc2E file-key"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Lifecycle Tracker & Heartbeat
# ─────────────────────────────────────────────────────────────────────────────


def test_lifecycle_tracker_persistence(tmp_path: Path) -> None:
    """Verify tracker records, persists, and reloads pod metadata."""
    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)

    tracker.track_pod(
        pod_id="pod-xyz",
        name="test-poc",
        gpu="NVIDIA A40",
        cost_per_hr=0.40,
        max_runtime_seconds=7200.0,
        max_budget_usd=10.0,
        idle_timeout_seconds=1800.0,
        auto_action="terminate",
    )

    # Reload in a new instance
    reloaded = LifecycleTracker(tracker_file)
    rec = reloaded.get_pod("pod-xyz")
    assert rec is not None
    assert rec["name"] == "test-poc"
    assert rec["cost_per_hr"] == 0.40
    assert rec["max_budget_usd"] == 10.0
    assert rec["auto_action"] == "terminate"
    assert rec["status"] == "RUNNING"


def test_lifecycle_tracker_heartbeat(tmp_path: Path) -> None:
    """Verify recording heartbeat updates last_heartbeat timestamp."""
    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)

    tracker.track_pod(pod_id="pod-123")
    old_hb = tracker.get_pod("pod-123")["last_heartbeat"]

    new_time = old_hb + 500.0
    tracker.record_heartbeat("pod-123", timestamp=new_time)

    rec = tracker.get_pod("pod-123")
    assert rec["last_heartbeat"] == new_time


def test_heartbeat_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify heartbeat CLI command touches the tracker without requiring API credentials."""
    tracker_file = tmp_path / "tracker.json"
    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "sys.argv", ["cloud_pod.py", "heartbeat", "pod-abc", "--timestamp", "1700000000.0"]
    ):
        main()

    captured = capsys.readouterr()
    assert "Recorded activity heartbeat for pod pod-abc." in captured.out

    tracker = LifecycleTracker(tracker_file)
    rec = tracker.get_pod("pod-abc")
    assert rec is not None
    assert rec["last_heartbeat"] == 1700000000.0


# ─────────────────────────────────────────────────────────────────────────────
# 4. Limit Evaluation (Budget, Max Runtime, Idle Timeout)
# ─────────────────────────────────────────────────────────────────────────────


def test_evaluate_limits_healthy() -> None:
    """Verify healthy pod within limits triggers no breach."""
    record = {
        "pod_id": "pod-1",
        "started_at": 1000.0,
        "last_heartbeat": 1000.0,
        "cost_per_hr": 1.0,
        "max_budget_usd": 10.0,
        "max_runtime_seconds": 3600.0,
        "idle_timeout_seconds": 600.0,
    }
    # Uptime: 1800s (0.5h), spend: $0.50, idle: 300s
    breached, reason, details = evaluate_limits(
        record=record,
        uptime_seconds=1800.0,
        cost_per_hr=1.0,
        now=1300.0,
    )
    assert not breached
    assert reason is None
    assert details is None


def test_evaluate_limits_hard_budget_exceeded() -> None:
    """Verify hard budget stop triggers when estimated spend meets or exceeds budget cap."""
    record = {
        "pod_id": "pod-1",
        "started_at": 1000.0,
        "last_heartbeat": 1000.0,
        "cost_per_hr": 2.0,
        "max_budget_usd": 5.0,
        "max_runtime_seconds": 36000.0,
        "idle_timeout_seconds": 3600.0,
    }
    # Uptime: 10800s (3h) @ $2.00/hr = $6.00 spend (budget: $5.00)
    breached, reason, details = evaluate_limits(
        record=record,
        uptime_seconds=10800.0,
        cost_per_hr=2.0,
        now=1000.0,
    )
    assert breached
    assert reason == "BUDGET_EXCEEDED"
    assert "Estimated spend $6.00 reached or exceeded budget limit of $5.00" in (details or "")


def test_evaluate_limits_max_runtime_exceeded() -> None:
    """Verify max runtime limit triggers when uptime meets or exceeds limit."""
    record = {
        "pod_id": "pod-1",
        "started_at": 1000.0,
        "last_heartbeat": 1000.0,
        "cost_per_hr": 0.10,
        "max_budget_usd": 100.0,
        "max_runtime_seconds": 3600.0,  # 1 hour
        "idle_timeout_seconds": 1800.0,
    }
    # Uptime: 3601s, spend: $0.10, now: 1100s (idle: 100s)
    breached, reason, details = evaluate_limits(
        record=record,
        uptime_seconds=3601.0,
        cost_per_hr=0.10,
        now=1100.0,
    )
    assert breached
    assert reason == "MAX_RUNTIME_EXCEEDED"
    assert "Total runtime 3601.0s reached or exceeded max runtime limit of 3600.0s" in (details or "")


def test_evaluate_limits_idle_timeout_exceeded() -> None:
    """Verify idle timeout triggers when elapsed time since last heartbeat exceeds threshold."""
    record = {
        "pod_id": "pod-1",
        "started_at": 1000.0,
        "last_heartbeat": 1000.0,
        "cost_per_hr": 1.0,
        "max_budget_usd": 100.0,
        "max_runtime_seconds": 36000.0,
        "idle_timeout_seconds": 600.0,  # 10 minutes
    }
    # Now: 1700s (idle for 700s > 600s threshold), uptime: 700s, spend: $0.19
    breached, reason, details = evaluate_limits(
        record=record,
        uptime_seconds=700.0,
        cost_per_hr=1.0,
        now=1700.0,
    )
    assert breached
    assert reason == "IDLE_TIMEOUT"
    assert "No activity heartbeat received for 700.0s (idle timeout threshold: 600.0s)" in (details or "")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Mocked RunPod GraphQL API
# ─────────────────────────────────────────────────────────────────────────────


def test_graphql_get_pod() -> None:
    """Verify get_pod parses RunPod GraphQL response correctly."""
    mock_pod_data = {
        "id": "pod-12345",
        "name": "gorgon-cuda-poc",
        "desiredStatus": "RUNNING",
        "costPerHr": 0.44,
        "uptimeSeconds": 3600,
        "machine": {"gpuDisplayName": "NVIDIA GeForce RTX 4090", "costPerHr": 0.44},
        "runtime": {
            "uptimeInSeconds": 3600,
            "ports": [{"ip": "198.51.100.1", "privatePort": 22, "publicPort": 12345}],
        },
    }

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        assert mode == "graphql"
        assert "pod(input: $input)" in query
        assert "pod-12345" not in query
        assert variables == {"input": {"podId": "pod-12345"}}
        return {"data": {"pod": mock_pod_data}}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    pod = client.get_pod("pod-12345")
    assert pod is not None
    assert pod["id"] == "pod-12345"
    assert pod["desiredStatus"] == "RUNNING"
    assert pod["machine"]["gpuDisplayName"] == "NVIDIA GeForce RTX 4090"


def test_graphql_get_pods() -> None:
    """Verify get_pods parses list of pods from RunPod GraphQL myself query."""
    mock_pods_list = [
        {"id": "pod-1", "name": "pod-one", "desiredStatus": "RUNNING"},
        {"id": "pod-2", "name": "pod-two", "desiredStatus": "STOPPED"},
    ]

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        assert "myself" in query
        assert variables is None
        return {"data": {"myself": {"pods": mock_pods_list}}}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    pods = client.get_pods()
    assert len(pods) == 2
    assert pods[0]["id"] == "pod-1"


def test_graphql_create_pod() -> None:
    """Verify create_pod issues deployment mutation with parameterized variables."""
    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        assert "podFindAndDeployOnDemand(input: $input)" in query
        assert "NVIDIA GeForce RTX 4090" not in query
        assert variables is not None
        assert variables["input"]["gpuTypeId"] == "NVIDIA GeForce RTX 4090"
        assert variables["input"]["name"] == "poc-run"
        return {"data": {"podFindAndDeployOnDemand": {"id": "pod-new", "name": "poc-run", "costPerHr": 0.44}}}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    res = client.create_pod(
        name="poc-run",
        image_name="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        gpu_type_id="NVIDIA GeForce RTX 4090",
        volume_in_gb=0,
        container_disk_in_gb=50,
    )
    assert res["id"] == "pod-new"
    assert res["costPerHr"] == 0.44


def test_graphql_create_pod_parameterizes_special_characters() -> None:
    """#442: Quotes, newlines, and braces in pod names and env vars stay in JSON variables."""
    captured_payload: dict = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(
                {"data": {"podFindAndDeployOnDemand": {"id": "pod-safe", "name": "ok", "costPerHr": 0.44}}}
            ).encode("utf-8")

    def fake_urlopen(req, timeout=30):
        captured_payload.update(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    tricky_name = 'pod-"evil"\n} mutation { podTerminate(input: {podId: "x"})'
    tricky_env = {
        'KEY_"1"': 'val\nwith\n"quotes" and {braces}',
    }

    client = RunPodClient(api_key="mock_key", api_mode="graphql")
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = client.create_pod(
            name=tricky_name,
            image_name="runpod/pytorch:2.4.0",
            gpu_type_id="NVIDIA A40",
            env=tricky_env,
        )

    assert res["id"] == "pod-safe"
    assert "podTerminate" not in captured_payload["query"]
    assert tricky_name not in captured_payload["query"]
    assert captured_payload["variables"]["input"]["name"] == tricky_name
    assert captured_payload["variables"]["input"]["env"] == [
        {"key": 'KEY_"1"', "value": 'val\nwith\n"quotes" and {braces}'}
    ]


def test_graphql_stop_and_terminate() -> None:
    """Verify stop_pod and terminate_pod issue respective GraphQL mutations."""
    stopped = False
    terminated = False

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        nonlocal stopped, terminated
        if "podStop" in query:
            stopped = True
            assert variables == {"input": {"podId": "pod-1"}}
            return {"data": {"podStop": {"id": "pod-1", "desiredStatus": "STOPPED"}}}
        if "podTerminate" in query:
            terminated = True
            assert variables == {"input": {"podId": "pod-1"}}
            return {"data": {"podTerminate": None}}
        raise ValueError(f"Unexpected query: {query}")

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    stop_res = client.stop_pod("pod-1")
    assert stopped
    assert stop_res["desiredStatus"] == "STOPPED"

    term_res = client.terminate_pod("pod-1")
    assert terminated
    assert term_res["status"] == "TERMINATED"


def test_graphql_error_handling() -> None:
    """Verify GraphQL error payload raises RuntimeError with clear message."""
    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        return {"errors": [{"message": "Pod not found or access denied."}]}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    with pytest.raises(RuntimeError, match="RunPod GraphQL error: Pod not found or access denied."):
        client.get_pod("nonexistent-pod")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Mocked RunPod REST API
# ─────────────────────────────────────────────────────────────────────────────


def test_rest_api_lifecycle() -> None:
    """Verify REST API v2 calls get, action (start/stop/restart), and delete endpoints properly."""
    endpoints_called: list[tuple[str, str, dict | None]] = []

    def mock_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        assert mode == "rest"
        endpoints_called.append((method, path, body))
        if method == "GET" and path == "v2/pods/pod-rest-1":
            return {"id": "pod-rest-1", "status": "RUNNING", "costPerHr": 0.40}
        if method == "POST" and path == "v2/pods/pod-rest-1/action":
            assert body is not None
            action = body["action"]
            status_map = {"start": "RUNNING", "stop": "STOPPED", "restart": "RUNNING", "terminate": "TERMINATED"}
            return {"id": "pod-rest-1", "status": status_map[action]}
        if method == "DELETE" and path == "v2/pods/pod-rest-1":
            return {}
        return {}

    client = RunPodClient(api_key="mock_key", transport=mock_transport)
    assert client.api_mode == "rest"
    pod = client.get_pod("pod-rest-1")
    assert pod is not None and pod["id"] == "pod-rest-1"

    assert client.start_pod("pod-rest-1")["status"] == "RUNNING"
    assert client.restart_pod("pod-rest-1")["status"] == "RUNNING"
    assert client.stop_pod("pod-rest-1")["status"] == "STOPPED"
    assert client.terminate_pod("pod-rest-1") == {"id": "pod-rest-1", "status": "TERMINATED"}

    with pytest.raises(ValueError, match="action must be one of"):
        client.pod_action("pod-rest-1", "invalid")

    assert ("GET", "v2/pods/pod-rest-1", None) in endpoints_called
    assert ("POST", "v2/pods/pod-rest-1/action", {"action": "start"}) in endpoints_called
    assert ("POST", "v2/pods/pod-rest-1/action", {"action": "restart"}) in endpoints_called
    assert ("POST", "v2/pods/pod-rest-1/action", {"action": "stop"}) in endpoints_called
    assert ("DELETE", "v2/pods/pod-rest-1", None) in endpoints_called


# ─────────────────────────────────────────────────────────────────────────────
# 7. Automated Lifecycle Watcher & Limit Enforcement
# ─────────────────────────────────────────────────────────────────────────────


def test_watch_pod_healthy_once(tmp_path: Path) -> None:
    """Verify watch_pod returns 0 when pod is within all limits."""
    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)
    tracker.track_pod(
        pod_id="pod-healthy",
        cost_per_hr=0.40,
        max_budget_usd=10.0,
        max_runtime_seconds=7200.0,
        idle_timeout_seconds=1800.0,
    )

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        return {
            "data": {
                "pod": {
                    "id": "pod-healthy",
                    "desiredStatus": "RUNNING",
                    "costPerHr": 0.40,
                    "runtime": {"uptimeInSeconds": 600},
                }
            }
        }

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    code = watch_pod(
        client=client,
        tracker=tracker,
        pod_id="pod-healthy",
        once=True,
    )
    assert code == 0


def test_watch_pod_terminates_on_budget_exceeded(tmp_path: Path) -> None:
    """Verify watch_pod executes pod termination when hard budget limit is exceeded."""
    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)
    tracker.track_pod(
        pod_id="pod-budget-breach",
        cost_per_hr=2.00,
        max_budget_usd=5.00,
        auto_action="terminate",
    )

    terminated = False

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        nonlocal terminated
        if "pod(" in query:
            return {
                "data": {
                    "pod": {
                        "id": "pod-budget-breach",
                        "desiredStatus": "RUNNING",
                        "costPerHr": 2.00,
                        "runtime": {"uptimeInSeconds": 10800},  # 3 hrs @ $2 = $6 > $5
                    }
                }
            }
        if "podTerminate" in query:
            terminated = True
            return {"data": {"podTerminate": None}}
        return {}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    code = watch_pod(
        client=client,
        tracker=tracker,
        pod_id="pod-budget-breach",
        once=True,
    )
    assert code == 2
    assert terminated

    rec = tracker.get_pod("pod-budget-breach")
    assert rec["status"] == "BUDGET_EXCEEDED"
    assert rec["action_taken"] == "terminate"


def test_watch_pod_stops_on_idle_timeout(tmp_path: Path) -> None:
    """Verify watch_pod stops pod when activity heartbeat times out."""
    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)
    # Set last heartbeat in the past
    past_time = time.time() - 3600.0  # 1 hr ago
    tracker.track_pod(
        pod_id="pod-idle-breach",
        cost_per_hr=0.40,
        max_budget_usd=50.00,
        idle_timeout_seconds=600.0,  # 10 min threshold
        auto_action="stop",
    )
    tracker.records["pod-idle-breach"]["last_heartbeat"] = past_time
    tracker.save()

    stopped = False

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        nonlocal stopped
        if "pod(" in query:
            return {
                "data": {
                    "pod": {
                        "id": "pod-idle-breach",
                        "desiredStatus": "RUNNING",
                        "costPerHr": 0.40,
                        "runtime": {"uptimeInSeconds": 3600},
                    }
                }
            }
        if "podStop" in query:
            stopped = True
            return {"data": {"podStop": {"id": "pod-idle-breach", "desiredStatus": "STOPPED"}}}
        return {}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    code = watch_pod(
        client=client,
        tracker=tracker,
        pod_id="pod-idle-breach",
        once=True,
    )
    assert code == 2
    assert stopped

    rec = tracker.get_pod("pod-idle-breach")
    assert rec["status"] == "IDLE_TIMEOUT"
    assert rec["action_taken"] == "stop"


def test_watch_pod_dry_run(tmp_path: Path) -> None:
    """Verify dry_run records breach without calling stop or terminate."""
    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)
    tracker.track_pod(
        pod_id="pod-dry",
        cost_per_hr=5.00,
        max_budget_usd=1.00,
        auto_action="terminate",
    )

    terminated = False

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        nonlocal terminated
        if "pod(" in query:
            return {
                "data": {
                    "pod": {
                        "id": "pod-dry",
                        "desiredStatus": "RUNNING",
                        "costPerHr": 5.00,
                        "runtime": {"uptimeInSeconds": 3600},
                    }
                }
            }
        if "podTerminate" in query:
            terminated = True
            return {"data": {"podTerminate": None}}
        return {}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    code = watch_pod(
        client=client,
        tracker=tracker,
        pod_id="pod-dry",
        once=True,
        dry_run=True,
    )
    assert code == 2
    assert not terminated  # dry_run prevented actual termination
    rec = tracker.get_pod("pod-dry")
    assert rec["status"] == "DRY_RUN_BUDGET_EXCEEDED"


# ─────────────────────────────────────────────────────────────────────────────
# 8. CLI Subcommand Invocations via main()
# ─────────────────────────────────────────────────────────────────────────────


def test_main_missing_api_key(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify commands requiring API key exit gracefully when RUNPOD_API_KEY is missing."""
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with mock.patch("scripts.cloud_pod.load_env", return_value={}):
        with pytest.raises(SystemExit) as exc_info:
            with mock.patch("sys.argv", ["cloud_pod.py", "list"]):
                main()
        assert "RUNPOD_API_KEY not found" in str(exc_info.value)


def test_main_list_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify list subcommand invokes client and formats active pod list."""
    mock_pods = [
        {
            "id": "pod-1",
            "name": "gorgon-run",
            "desiredStatus": "RUNNING",
            "machine": {"gpuDisplayName": "NVIDIA A40"},
        }
    ]
    with mock.patch("scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}), mock.patch.object(
        RunPodClient, "get_pods", return_value=mock_pods
    ):
        with mock.patch("sys.argv", ["cloud_pod.py", "list"]):
            main()
        captured = capsys.readouterr()
        assert "Active pods (1):" in captured.out
        assert "pod-1" in captured.out
        assert "gorgon-run" in captured.out


def test_main_status_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify status subcommand prints pod status and tracker metrics."""
    mock_pod = {
        "id": "pod-123",
        "name": "gorgon-test",
        "desiredStatus": "RUNNING",
        "costPerHr": 0.44,
        "runtime": {"uptimeInSeconds": 3600},
        "machine": {"gpuDisplayName": "NVIDIA GeForce RTX 4090"},
    }
    with mock.patch("scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}), mock.patch.object(
        RunPodClient, "get_pod", return_value=mock_pod
    ):
        with mock.patch("sys.argv", ["cloud_pod.py", "status", "pod-123"]):
            main()
        captured = capsys.readouterr()
        assert "=== RunPod Instance Status ===" in captured.out
        assert "pod-123" in captured.out
        assert "NVIDIA GeForce RTX 4090" in captured.out
        assert "$0.44" in captured.out


def test_main_stop_and_terminate_subcommands(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Verify stop and terminate CLI subcommands call client and update tracker."""
    tracker_file = tmp_path / "tracker.json"
    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), mock.patch.object(RunPodClient, "stop_pod", return_value={"status": "STOPPED"}), mock.patch.object(
        RunPodClient, "terminate_pod", return_value={"status": "TERMINATED"}
    ):
        with mock.patch("sys.argv", ["cloud_pod.py", "stop", "pod-target"]):
            main()
        out_stop = capsys.readouterr().out
        assert "Stopping pod pod-target..." in out_stop

        tracker = LifecycleTracker(tracker_file)
        assert tracker.get_pod("pod-target")["status"] == "STOPPED"

        with mock.patch("sys.argv", ["cloud_pod.py", "terminate", "pod-target"]):
            main()
        out_term = capsys.readouterr().out
        assert "Terminating pod pod-target..." in out_term
        assert tracker.get_pod("pod-target")["status"] == "TERMINATED"


def test_main_launch_subcommand(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Verify launch command resolves template, injects split R2+AWS env, and registers tracker."""
    tracker_file = tmp_path / "tracker.json"
    mock_new_pod = {
        "id": "pod-new-777",
        "name": "custom-name",
        "desiredStatus": "RUNNING",
        "costPerHr": 0.40,
    }
    mock_env = {
        "RUNPOD_API_KEY": "dummy_key",
        "R2_ACCESS_KEY_ID": "r2-key",
        "R2_SECRET_ACCESS_KEY": "r2-secret",
        "R2_ENDPOINT_URL_S3": "https://acc.r2.cloudflarestorage.com",
        "R2_DEFAULT_REGION": "auto",
        "R2_BUCKET": "gorgon-training",
        "R2_TOKEN": "r2-tok",
        "AWS_ACCESS_KEY_ID": "aws-key",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_ENDPOINT_URL_S3": "https://s3.amazonaws.com",
        "HF_TOKEN": "hf-tok",
    }
    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value=mock_env
    ), mock.patch.object(RunPodClient, "get_pods", return_value=[]), mock.patch.object(
        RunPodClient, "create_pod", return_value=mock_new_pod
    ) as mock_create:
        with mock.patch(
            "sys.argv",
            [
                "cloud_pod.py",
                "launch",
                "--template",
                "a40",
                "--name",
                "custom-name",
                "--max-budget",
                "12.50",
                "--no-wait",
            ],
        ):
            main()

        captured = capsys.readouterr()
        assert "Pod created! ID: pod-new-777" in captured.out
        assert "Hard budget cap: $12.50" in captured.out

        sent_env = mock_create.call_args.kwargs["env"]
        for key in (
            "R2_ACCESS_KEY_ID",
            "R2_SECRET_ACCESS_KEY",
            "R2_ENDPOINT_URL_S3",
            "R2_DEFAULT_REGION",
            "R2_BUCKET",
            "R2_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_DEFAULT_REGION",
            "AWS_ENDPOINT_URL_S3",
            "HF_TOKEN",
        ):
            assert sent_env[key] == mock_env[key]

        tracker = LifecycleTracker(tracker_file)
        rec = tracker.get_pod("pod-new-777")
        assert rec is not None
        assert rec["name"] == "custom-name"
        assert rec["gpu"] == "NVIDIA A40"
        assert rec["max_budget_usd"] == 12.50


def test_main_launch_reuses_existing_active_pod(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """#441: Retrying launch with an existing active pod name must not call create_pod."""
    tracker_file = tmp_path / "tracker.json"
    existing_pods = [
        {
            "id": "pod-existing-1",
            "name": "gorgon-poc-retry",
            "desiredStatus": "RUNNING",
            "costPerHr": 0.40,
        }
    ]
    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), mock.patch.object(RunPodClient, "get_pods", return_value=existing_pods), mock.patch.object(
        RunPodClient, "create_pod"
    ) as mock_create:
        with mock.patch(
            "sys.argv",
            ["cloud_pod.py", "launch", "--template", "a40", "--name", "gorgon-poc-retry", "--no-wait"],
        ):
            main()

        mock_create.assert_not_called()
        captured = capsys.readouterr()
        assert "Reusing existing active pod 'gorgon-poc-retry'! ID: pod-existing-1" in captured.out
        assert "RUNNING" in captured.out


def test_main_launch_force_new_creates_despite_existing(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """#441: --force-new explicitly bypasses existing-pod reuse."""
    tracker_file = tmp_path / "tracker.json"
    existing_pods = [
        {"id": "pod-existing-1", "name": "gorgon-poc-retry", "desiredStatus": "RUNNING", "costPerHr": 0.40}
    ]
    mock_new_pod = {"id": "pod-new-2", "name": "gorgon-poc-retry", "desiredStatus": "RUNNING", "costPerHr": 0.40}
    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), mock.patch.object(RunPodClient, "get_pods", return_value=existing_pods), mock.patch.object(
        RunPodClient, "create_pod", return_value=mock_new_pod
    ) as mock_create:
        with mock.patch(
            "sys.argv",
            [
                "cloud_pod.py",
                "launch",
                "--template",
                "a40",
                "--name",
                "gorgon-poc-retry",
                "--force-new",
                "--no-wait",
            ],
        ):
            main()

        mock_create.assert_called_once()
        assert "Pod created! ID: pod-new-2" in capsys.readouterr().out


@pytest.mark.parametrize("inactive_status", ["TERMINATED", "EXITED", "STOPPED"])
def test_main_launch_ignores_inactive_pod_with_same_name(
    inactive_status: str, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """#441: Terminated/exited/stopped pods with the same name do not block launching a new pod."""
    tracker_file = tmp_path / "tracker.json"
    existing_pods = [
        {"id": "pod-old-dead", "name": "gorgon-poc-retry", "desiredStatus": inactive_status, "costPerHr": 0.40}
    ]
    mock_new_pod = {"id": "pod-fresh-3", "name": "gorgon-poc-retry", "desiredStatus": "RUNNING", "costPerHr": 0.40}
    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), mock.patch.object(RunPodClient, "get_pods", return_value=existing_pods), mock.patch.object(
        RunPodClient, "create_pod", return_value=mock_new_pod
    ) as mock_create:
        with mock.patch(
            "sys.argv",
            ["cloud_pod.py", "launch", "--template", "a40", "--name", "gorgon-poc-retry", "--no-wait"],
        ):
            main()

        mock_create.assert_called_once()
        assert "Pod created! ID: pod-fresh-3" in capsys.readouterr().out


# ─────────────────────────────────────────────────────────────────────────────
# 9. Multi-GPU Provisioning & Templates (#430)
# ─────────────────────────────────────────────────────────────────────────────


def test_graphql_and_rest_create_pod_multi_gpu_and_network_volume() -> None:
    """#430: gpuCount and networkVolumeId serialize cleanly across GraphQL and REST."""
    gql_captured: dict = {}

    def gql_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        assert mode == "graphql"
        assert variables is not None
        gql_captured.update(variables["input"])
        return {"data": {"podFindAndDeployOnDemand": {"id": "pod-4x", "costPerHr": 9.96}}}

    client_gql = RunPodClient(api_key="mock_key", api_mode="graphql", transport=gql_transport)
    res_gql = client_gql.create_pod(
        name="mvp-4x",
        image_name="runpod/pytorch:2.4.0",
        gpu_type_id="NVIDIA A100-SXM4-80GB",
        gpu_count=4,
        network_volume_id="vol-abc123",
    )
    assert res_gql["id"] == "pod-4x"
    assert gql_captured["gpuCount"] == 4
    assert gql_captured["networkVolumeId"] == "vol-abc123"

    rest_captured: dict = {}

    def rest_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        assert mode == "rest"
        assert method == "POST" and path == "v2/pods"
        assert body is not None
        rest_captured.update(body)
        return {"id": "pod-8x", "costPerHr": 31.12}

    client_rest = RunPodClient(api_key="mock_key", api_mode="rest", transport=rest_transport)
    res_rest = client_rest.create_pod(
        name="mvp-8x",
        image_name="runpod/pytorch:2.4.0",
        gpu_type_id="NVIDIA H100 80GB HBM3",
        gpu_count=8,
        network_volume_id="vol-xyz789",
    )
    assert res_rest["id"] == "pod-8x"
    assert rest_captured["gpuCount"] == 8
    assert rest_captured["networkVolumeId"] == "vol-xyz789"


def test_create_pod_rejects_non_positive_gpu_count() -> None:
    """#430: create_pod validates gpu_count >= 1."""
    client = RunPodClient(api_key="mock_key", api_mode="graphql")
    with pytest.raises(ValueError, match="gpu_count must be >= 1"):
        client.create_pod(
            name="bad",
            image_name="runpod/pytorch:2.4.0",
            gpu_type_id="NVIDIA A100-SXM4-80GB",
            gpu_count=0,
        )


@pytest.mark.parametrize(
    ("template", "expected_gpu", "expected_count", "expected_rate"),
    [
        ("4x-a100-sxm4", "NVIDIA A100-SXM4-80GB", 4, 9.96),
        ("4x-h100-sxm", "NVIDIA H100 80GB HBM3", 4, 15.56),
        ("4x-a40", "NVIDIA A40", 4, 1.60),
    ],
)
def test_main_launch_multi_gpu_template_tracks_aggregate_cost_and_nccl_env(
    template: str,
    expected_gpu: str,
    expected_count: int,
    expected_rate: float,
    tmp_path: Path,
) -> None:
    """#430: Multi-GPU templates pass gpu_count, aggregate rate, and NCCL env."""
    tracker_file = tmp_path / "tracker.json"
    captured_kwargs: dict = {}

    def fake_create(self, **kwargs):
        captured_kwargs.update(kwargs)
        return {"id": f"pod-{template}", "name": kwargs["name"], "desiredStatus": "RUNNING"}

    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), mock.patch.object(RunPodClient, "get_pods", return_value=[]), mock.patch.object(
        RunPodClient, "create_pod", new=fake_create
    ):
        with mock.patch(
            "sys.argv",
            [
                "cloud_pod.py",
                "launch",
                "--template",
                template,
                "--name",
                f"mvp-{template}",
                "--network-volume-id",
                "vol-mvp-01",
                "--no-wait",
            ],
        ):
            main()

    assert captured_kwargs["gpu_type_id"] == expected_gpu
    assert captured_kwargs["gpu_count"] == expected_count
    assert captured_kwargs["network_volume_id"] == "vol-mvp-01"
    assert captured_kwargs["env"]["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1"

    tracker = LifecycleTracker(tracker_file)
    rec = tracker.get_pod(f"pod-{template}")
    assert rec is not None
    assert rec["gpu_count"] == expected_count
    assert rec["cost_per_hr"] == pytest.approx(expected_rate)


def test_main_launch_gpu_count_override_and_validation(tmp_path: Path) -> None:
    """#430: --gpu-count overrides single-GPU template and rejects values < 1."""
    tracker_file = tmp_path / "tracker.json"
    captured_kwargs: dict = {}

    def fake_create(self, **kwargs):
        captured_kwargs.update(kwargs)
        return {"id": "pod-8x-override", "name": kwargs["name"], "desiredStatus": "RUNNING"}

    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), mock.patch.object(RunPodClient, "get_pods", return_value=[]), mock.patch.object(
        RunPodClient, "create_pod", new=fake_create
    ):
        with mock.patch(
            "sys.argv",
            [
                "cloud_pod.py",
                "launch",
                "--template",
                "h100-sxm",
                "--gpu-count",
                "8",
                "--name",
                "mvp-8x-h100",
                "--no-wait",
            ],
        ):
            main()

    assert captured_kwargs["gpu_count"] == 8
    assert captured_kwargs["env"]["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1"
    rec = LifecycleTracker(tracker_file).get_pod("pod-8x-override")
    assert rec is not None
    assert rec["gpu_count"] == 8
    assert rec["cost_per_hr"] == pytest.approx(3.89 * 8)

    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), pytest.raises(SystemExit) as exc_info:
        with mock.patch(
            "sys.argv",
            ["cloud_pod.py", "launch", "--template", "h100-sxm", "--gpu-count", "0", "--no-wait"],
        ):
            main()
    assert exc_info.value.code == 2

    # Negative --gpu-count also rejected
    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), pytest.raises(SystemExit) as exc_neg:
        with mock.patch(
            "sys.argv",
            ["cloud_pod.py", "launch", "--template", "h100-sxm", "--gpu-count", "-2", "--no-wait"],
        ):
            main()
    assert exc_neg.value.code == 2


def test_sdk_graphql_rest_parity_custom_env_and_nccl_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    """#430: GraphQL, REST, and SDK modes preserve custom env, inject NCCL for gpu_count>1, and strip volume ID."""
    import types

    caller_env = {"CUSTOM_FLAG": "yes", "R2_BUCKET": "gorgon-training"}
    caller_env_snapshot = dict(caller_env)

    # 1. SDK mode parity
    sdk_captured: dict = {}
    fake_runpod = types.ModuleType("runpod")
    fake_runpod.api_key = ""

    def fake_sdk_create(**kwargs):
        sdk_captured.update(kwargs)
        return {"id": "pod-sdk-4x", "costPerHr": 9.96}

    fake_runpod.create_pod = fake_sdk_create
    monkeypatch.setitem(sys.modules, "runpod", fake_runpod)

    client_sdk = RunPodClient(api_key="sdk_key", api_mode="sdk")
    res_sdk = client_sdk.create_pod(
        name="mvp-sdk",
        image_name="runpod/pytorch:2.4.0",
        gpu_type_id="NVIDIA A100-SXM4-80GB",
        gpu_count=4,
        env=caller_env,
        network_volume_id="  vol-sdk-9  ",
    )
    assert res_sdk["id"] == "pod-sdk-4x"
    assert sdk_captured["gpu_count"] == 4
    assert sdk_captured["network_volume_id"] == "vol-sdk-9"
    assert sdk_captured["env"]["CUSTOM_FLAG"] == "yes"
    assert sdk_captured["env"]["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1"
    # Caller's dict must not be mutated
    assert caller_env == caller_env_snapshot

    # 2. REST mode preserves explicit TORCH_NCCL_ASYNC_ERROR_HANDLING and omits whitespace-only volume ID
    rest_captured: dict = {}

    def rest_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        rest_captured.update(body or {})
        return {"id": "pod-rest-4x"}

    client_rest = RunPodClient(api_key="rest_key", api_mode="rest", transport=rest_transport)
    client_rest.create_pod(
        name="mvp-rest",
        image_name="runpod/pytorch:2.4.0",
        gpu_type_id="NVIDIA A100-SXM4-80GB",
        gpu_count=4,
        env={"CUSTOM_FLAG": "yes", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "0"},
        network_volume_id="   ",
    )
    assert rest_captured["gpuCount"] == 4
    assert "networkVolumeId" not in rest_captured
    assert rest_captured["env"]["CUSTOM_FLAG"] == "yes"
    assert rest_captured["env"]["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "0"

    # 3. GraphQL mode converts env dict + NCCL injection into [{key, value}] list
    gql_captured: dict = {}

    def gql_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        gql_captured.update((variables or {}).get("input", {}))
        return {"data": {"podFindAndDeployOnDemand": {"id": "pod-gql-4x"}}}

    client_gql = RunPodClient(api_key="gql_key", api_mode="graphql", transport=gql_transport)
    client_gql.create_pod(
        name="mvp-gql",
        image_name="runpod/pytorch:2.4.0",
        gpu_type_id="NVIDIA A100-SXM4-80GB",
        gpu_count=4,
        env=caller_env,
    )
    env_map = {item["key"]: item["value"] for item in gql_captured["env"]}
    assert env_map["CUSTOM_FLAG"] == "yes"
    assert env_map["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1"

    # Boolean gpu_count rejected
    with pytest.raises(ValueError, match="gpu_count must be >= 1"):
        client_gql.create_pod(
            name="bad-bool",
            image_name="runpod/pytorch:2.4.0",
            gpu_type_id="NVIDIA A100-SXM4-80GB",
            gpu_count=False,  # type: ignore[arg-type]
        )


def test_tracker_preserves_multi_gpu_count_on_subsequent_updates(tmp_path: Path) -> None:
    """#430: Subsequent track_pod/heartbeat/update_status calls must not reset gpu_count to 1."""
    tracker = LifecycleTracker(tmp_path / "tracker.json")
    tracker.track_pod(pod_id="pod-8x", name="mvp-8x", gpu="NVIDIA H100 80GB HBM3", gpu_count=8, cost_per_hr=31.12)
    tracker.track_pod(pod_id="pod-8x", max_budget_usd=500.0)
    tracker.record_heartbeat("pod-8x", timestamp=12345.0)
    tracker.update_status("pod-8x", "RUNNING")

    rec = tracker.get_pod("pod-8x")
    assert rec is not None
    assert rec["gpu_count"] == 8
    assert rec["cost_per_hr"] == pytest.approx(31.12)
    assert rec["max_budget_usd"] == pytest.approx(500.0)


def test_watch_pod_ingests_fresh_remote_r2_heartbeat(tmp_path: Path) -> None:
    """#431: Fresh remote R2 heartbeat refreshes tracker last_heartbeat and prevents false idle timeout."""
    pytest.importorskip("fsspec")
    from src.data.r2_sync import upload_json_atomic

    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)
    stale_time = time.time() - 3600.0
    tracker.track_pod(
        pod_id="pod-r2-hb-ok",
        cost_per_hr=2.0,
        max_budget_usd=50.0,
        idle_timeout_seconds=600.0,
        auto_action="terminate",
    )
    tracker.records["pod-r2-hb-ok"]["last_heartbeat"] = stale_time
    tracker.save()

    fresh_ts = time.time()
    hb_uri = f"file://{tmp_path / 'remote_hb' / 'heartbeat.json'}"
    upload_json_atomic({"status": "running", "step": 100, "timestamp": fresh_ts}, hb_uri)

    terminated = False

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        nonlocal terminated
        if "pod(" in query:
            return {
                "data": {
                    "pod": {
                        "id": "pod-r2-hb-ok",
                        "desiredStatus": "RUNNING",
                        "costPerHr": 2.0,
                        "runtime": {"uptimeInSeconds": 1800},
                    }
                }
            }
        if "podTerminate" in query:
            terminated = True
            return {"data": {"podTerminate": None}}
        return {}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    code = watch_pod(
        client=client,
        tracker=tracker,
        pod_id="pod-r2-hb-ok",
        idle_timeout_minutes=10.0,
        once=True,
        heartbeat_uri=hb_uri,
    )
    assert code == 0
    assert not terminated
    rec = tracker.get_pod("pod-r2-hb-ok")
    assert rec is not None
    assert rec["last_heartbeat"] == pytest.approx(fresh_ts)


def test_watch_pod_remote_heartbeat_missing_stale_and_budget_limits(tmp_path: Path) -> None:
    """#431: Missing/stale remote heartbeat does not crash watcher and still enforces idle/budget/runtime limits."""
    pytest.importorskip("fsspec")
    from src.data.r2_sync import upload_json_atomic

    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)
    stale_time = time.time() - 3600.0
    tracker.track_pod(
        pod_id="pod-r2-hb-missing",
        cost_per_hr=2.0,
        max_budget_usd=50.0,
        idle_timeout_seconds=600.0,
        auto_action="stop",
    )
    tracker.records["pod-r2-hb-missing"]["last_heartbeat"] = stale_time
    tracker.save()

    stopped = False

    def mock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        nonlocal stopped
        if "pod(" in query:
            return {
                "data": {
                    "pod": {
                        "id": "pod-r2-hb-missing",
                        "desiredStatus": "RUNNING",
                        "costPerHr": 2.0,
                        "runtime": {"uptimeInSeconds": 1800},
                    }
                }
            }
        if "podStop" in query:
            stopped = True
            return {"data": {"podStop": {"id": "pod-r2-hb-missing", "desiredStatus": "STOPPED"}}}
        return {}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=mock_transport)
    missing_uri = f"file://{tmp_path / 'does_not_exist' / 'heartbeat.json'}"
    code = watch_pod(
        client=client,
        tracker=tracker,
        pod_id="pod-r2-hb-missing",
        once=True,
        heartbeat_uri=missing_uri,
    )
    assert code == 2
    assert stopped
    assert tracker.get_pod("pod-r2-hb-missing")["status"] == "IDLE_TIMEOUT"

    # Even with a fresh remote heartbeat, BUDGET_EXCEEDED still triggers termination
    fresh_hb_uri = f"file://{tmp_path / 'remote_hb_budget' / 'heartbeat.json'}"
    upload_json_atomic({"status": "running", "step": 500, "timestamp": time.time()}, fresh_hb_uri)
    tracker.track_pod(
        pod_id="pod-r2-budget",
        cost_per_hr=10.0,
        max_budget_usd=5.0,
        idle_timeout_seconds=600.0,
        auto_action="terminate",
    )
    terminated = False

    def budget_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        nonlocal terminated
        if "pod(" in query:
            return {
                "data": {
                    "pod": {
                        "id": "pod-r2-budget",
                        "desiredStatus": "RUNNING",
                        "costPerHr": 10.0,
                        "runtime": {"uptimeInSeconds": 3600},  # $10 > $5 cap
                    }
                }
            }
        if "podTerminate" in query:
            terminated = True
            return {"data": {"podTerminate": None}}
        return {}

    client2 = RunPodClient(api_key="mock_key", api_mode="graphql", transport=budget_transport)
    code2 = watch_pod(
        client=client2,
        tracker=tracker,
        pod_id="pod-r2-budget",
        once=True,
        heartbeat_uri=fresh_hb_uri,
    )
    assert code2 == 2
    assert terminated
    assert tracker.get_pod("pod-r2-budget")["status"] == "BUDGET_EXCEEDED"

    # CLI watch --heartbeat-uri passes flag through
    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tracker_file), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy_key"}
    ), mock.patch("scripts.cloud_pod.watch_pod", return_value=0) as mock_watch:
        with pytest.raises(SystemExit) as exc_info:
            with mock.patch(
                "sys.argv",
                ["cloud_pod.py", "watch", "pod-r2-hb-ok", "--once", "--heartbeat-uri", fresh_hb_uri],
            ):
                main()
        assert exc_info.value.code == 0
        assert mock_watch.call_args.kwargs["heartbeat_uri"] == fresh_hb_uri


def test_watch_pod_remote_heartbeat_ignores_stale_corrupt_and_does_not_regress(tmp_path: Path) -> None:
    """#431 adversarial: stale/older/corrupt remote heartbeats never regress LifecycleTracker or crash watch_pod."""
    pytest.importorskip("fsspec")
    from src.data.r2_sync import upload_json_atomic

    tracker_file = tmp_path / "tracker.json"
    tracker = LifecycleTracker(tracker_file)
    now = time.time()

    def healthy_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        if "pod(" in query:
            return {
                "data": {
                    "pod": {
                        "id": (variables or {}).get("podId", "pod-adv"),
                        "desiredStatus": "RUNNING",
                        "costPerHr": 2.0,
                        "runtime": {"uptimeInSeconds": 120},
                    }
                }
            }
        return {}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=healthy_transport)

    # 1. Newly started pod with last_heartbeat=None must NOT regress to an older remote heartbeat from a previous run
    tracker.track_pod(
        pod_id="pod-fresh-start",
        cost_per_hr=2.0,
        max_budget_usd=50.0,
        idle_timeout_seconds=600.0,
        auto_action="terminate",
    )
    tracker.records["pod-fresh-start"]["started_at"] = now - 30.0
    tracker.records["pod-fresh-start"]["last_heartbeat"] = None
    tracker.save()

    old_run_hb = f"file://{tmp_path / 'old_run' / 'heartbeat.json'}"
    upload_json_atomic({"status": "completed", "step": 999, "timestamp": now - 7200.0}, old_run_hb)

    code = watch_pod(
        client=client,
        tracker=tracker,
        pod_id="pod-fresh-start",
        once=True,
        heartbeat_uri=old_run_hb,
    )
    assert code == 0, "Stale remote heartbeat from a previous run must not trigger false IDLE_TIMEOUT"
    assert tracker.get_pod("pod-fresh-start")["last_heartbeat"] is None

    # 2. Pod with recent last_heartbeat must NOT regress to older remote heartbeat, corrupt JSON, or non-numeric timestamp
    tracker.track_pod(
        pod_id="pod-adv",
        cost_per_hr=2.0,
        max_budget_usd=50.0,
        idle_timeout_seconds=600.0,
        auto_action="terminate",
    )
    recent_hb = now - 10.0
    tracker.records["pod-adv"]["last_heartbeat"] = recent_hb
    tracker.save()

    corrupt_path = tmp_path / "corrupt_hb.json"
    for raw_content in (
        "{not valid json",
        "[1, 2, 3]",
        '{"timestamp": true}',
        '{"timestamp": "9999999999"}',
        '{"timestamp": null}',
        '{"timestamp": NaN}',
        f'{{"timestamp": {now - 5000.0}}}',
    ):
        corrupt_path.write_text(raw_content, encoding="utf-8")
        rc = watch_pod(
            client=client,
            tracker=tracker,
            pod_id="pod-adv",
            once=True,
            heartbeat_uri=f"file://{corrupt_path}",
        )
        assert rc == 0
        assert tracker.get_pod("pod-adv")["last_heartbeat"] == pytest.approx(recent_hb)


def test_create_pod_sets_volume_mount_path_when_volume_positive() -> None:
    """Verify volumeMountPath / volume_mount_path is '/workspace' iff volume_in_gb > 0 across GraphQL, REST, and SDK."""
    # 1. GraphQL mode
    gql_calls: list[dict] = []

    def gql_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        gql_calls.append(dict((variables or {}).get("input", {})))
        return {"data": {"podFindAndDeployOnDemand": {"id": "pod-gql", "name": "test", "costPerHr": 0.44}}}

    gql_client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=gql_transport)
    gql_client.create_pod(name="with-vol", image_name="img", gpu_type_id="GPU", volume_in_gb=100)
    gql_client.create_pod(name="no-vol", image_name="img", gpu_type_id="GPU", volume_in_gb=0)
    assert gql_calls[0]["volumeInGb"] == 100
    assert gql_calls[0]["volumeMountPath"] == "/workspace"
    assert gql_calls[1]["volumeInGb"] == 0
    assert "volumeMountPath" not in gql_calls[1]

    # 2. REST mode
    rest_calls: list[dict] = []

    def rest_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        rest_calls.append(dict(body or {}))
        return {"id": "pod-rest", "name": "test"}

    rest_client = RunPodClient(api_key="mock_key", api_mode="rest", transport=rest_transport)
    rest_client.create_pod(name="with-vol", image_name="img", gpu_type_id="GPU", volume_in_gb=200)
    rest_client.create_pod(name="no-vol", image_name="img", gpu_type_id="GPU", volume_in_gb=0)
    assert rest_calls[0]["volumeInGb"] == 200
    assert rest_calls[0]["volumeMountPath"] == "/workspace"
    assert rest_calls[1]["volumeInGb"] == 0
    assert "volumeMountPath" not in rest_calls[1]

    # 3. SDK mode
    sdk_calls: list[dict] = []

    class _FakeRunPodSDK:
        api_key = ""

        @staticmethod
        def create_pod(**kwargs):
            sdk_calls.append(kwargs)
            return {"id": "pod-sdk"}

    sdk_client = RunPodClient(api_key="mock_key", api_mode="sdk")
    with mock.patch.dict(sys.modules, {"runpod": _FakeRunPodSDK}):
        sdk_client.create_pod(name="with-vol", image_name="img", gpu_type_id="GPU", volume_in_gb=50)
        sdk_client.create_pod(name="no-vol", image_name="img", gpu_type_id="GPU", volume_in_gb=0)
    assert sdk_calls[0]["volume_in_gb"] == 50
    assert sdk_calls[0]["volume_mount_path"] == "/workspace"
    assert sdk_calls[1]["volume_in_gb"] == 0
    assert "volume_mount_path" not in sdk_calls[1]


def test_build_self_terminating_command_and_verify_terminated() -> None:
    """In-pod EXIT trap + idle watchdog flushes R2 and self-terminates via runpodctl + GraphQL fallback (#576)."""
    from scripts.cloud_pod import (
        RunPodClient,
        build_self_terminating_command,
        verify_pod_terminated,
    )

    script = build_self_terminating_command(
        "torchrun --standalone --nproc_per_node=4 scripts/train_dist.py --config config/gorgon-0.1.0.yaml",
        r2_ckpt_uri="s3://gorgon-training/ckpt/0.1.0/",
        local_ckpt_dir="/tmp/gorgon-spot-run",
        heartbeat_file="/tmp/gorgon-spot-run/heartbeat.json",
        idle_timeout_seconds=900,
    )
    assert "trap '_gorgon_on_exit' EXIT TERM INT" in script
    assert 'runpodctl pod delete "$RUNPOD_POD_ID"' in script
    assert 'runpodctl remove pod "$RUNPOD_POD_ID"' in script
    assert 'base_url = "https://api.runpod.io/v2"' in script
    assert 'quoted_id = urllib.parse.quote(pod_id, safe="")' in script
    assert '_rest(f"pods/{quoted_id}", method="DELETE")' in script
    assert '_rest(f"pods/{quoted_id}", method="GET")' in script
    assert "sync_checkpoint_to_r2" in script
    assert "GORGON_IDLE_TIMEOUT_SECONDS=900" in script
    # API key must be sent in Authorization Bearer header, never in URL query string
    assert "api_key={" not in script
    assert '"Authorization": f"Bearer {api_key}"' in script

    # shlex.quote wrapping must single-quote the script so outer shells cannot expand $RUNPOD_POD_ID or $(date +%s)
    import shlex
    docker_args = f"bash -c {shlex.quote(script)}"
    assert docker_args.startswith("bash -c '")
    assert "$RUNPOD_POD_ID" in docker_args
    assert "$(date +%s)" in docker_args
    # Verify bash parses shlex.quote(script) back to the exact unexpanded script
    import subprocess as _sp
    echoed = _sp.run(
        ["bash", "-c", f"printf '%s' {shlex.quote(script)}"],
        text=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "RUNPOD_POD_ID": "SHOULD_NOT_EXPAND"},
        check=True,
    )
    assert "SHOULD_NOT_EXPAND" not in echoed.stdout
    assert "$RUNPOD_POD_ID" in echoed.stdout
    assert "$(date +%s)" in echoed.stdout

    with pytest.raises(ValueError, match="non-empty"):
        build_self_terminating_command("   ")

    # verify_pod_terminated succeeds when pod transitions to TERMINATED or disappears
    states = iter([{"id": "p1", "desiredStatus": "RUNNING"}, {"id": "p1", "desiredStatus": "TERMINATED"}])

    def _transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        return {"data": {"pod": next(states)}}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=_transport)
    assert verify_pod_terminated(client, "p1", retries=3, delay_seconds=0.0) is True

    # verify_pod_terminated retries across transient API errors and returns False on persistent failure
    flaky_calls = {"n": 0}

    def _flaky_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        flaky_calls["n"] += 1
        if flaky_calls["n"] == 1:
            raise RuntimeError("transient 502")
        return {"data": {"pod": {"id": "p2", "desiredStatus": "TERMINATED"}}}

    flaky_client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=_flaky_transport)
    assert verify_pod_terminated(flaky_client, "p2", retries=2, delay_seconds=0.0) is True

    def _err_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        raise RuntimeError("api unreachable")

    err_client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=_err_transport)
    assert verify_pod_terminated(err_client, "p3", retries=2, delay_seconds=0.0) is False

    # Live bash execution check: exported env vars preserve special chars/spaces and teardown is immediate
    import subprocess
    live_script = build_self_terminating_command(
        "python3 -c \"import os; print(os.environ['GORGON_LOCAL_CKPT_DIR'], os.environ['GORGON_VERIFY_TERMINATED'])\"",
        r2_ckpt_uri="s3://bucket/ckpt/",
        local_ckpt_dir="/tmp/dir with spaces $HOME",
        heartbeat_file="/tmp/nonexistent-hb.json",
        idle_timeout_seconds=60,
        verify_terminated=False,
    )
    syntax = subprocess.run(["bash", "-n"], input=live_script, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr
    t0 = time.monotonic()
    ran = subprocess.run(["bash", "-c", live_script], text=True, capture_output=True, env={"PATH": "/usr/bin:/bin"})
    elapsed = time.monotonic() - t0
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == "/tmp/dir with spaces $HOME 0"
    assert elapsed < 3.0, f"Watchdog teardown hung for {elapsed:.2f}s"


def test_prebaked_dockerfile_and_skypilot_010_recipe() -> None:
    """Pre-baked CUDA Dockerfile and SkyPilot spot recipe satisfy 0.1.0 readiness invariants (#576)."""
    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    dockerfile = (repo_root / "deploy" / "docker" / "Dockerfile.gorgon-cuda").read_text(encoding="utf-8")
    for token in (
        "runpod/pytorch:",
        "flash-linear-attention",
        "torchao",
        "gorgon-tok",
        "/tmp/gorgon-cache",
        "ARG RUNPODCTL_VERSION=",
        "runpodctl-linux-amd64",
    ):
        assert token in dockerfile, f"Missing {token!r} in Dockerfile.gorgon-cuda"
    assert "|| true" not in dockerfile, "Dockerfile.gorgon-cuda must fail fast (no '|| true')"

    sky_path = repo_root / "deploy" / "skypilot" / "gorgon-spot-pretrain.yaml"
    sky = yaml.safe_load(sky_path.read_text(encoding="utf-8"))
    # RunPod retired Spot pods; RunPod-pinned recipe keeps use_spot=False (override with --use-spot --cloud any)
    assert sky["resources"]["use_spot"] is False
    assert "gorgon-cuda" in str(sky["resources"].get("image_id", ""))
    envs = sky["envs"]
    assert envs["GORGON_CONFIG"] == "config/gorgon-0.1.0.yaml"
    assert envs["GORGON_R2_CACHE_DIR"] == "/tmp/gorgon-cache"
    assert int(envs["GORGON_CKPT_EVERY_MINUTES"]) in range(15, 21)
    assert int(envs["GORGON_TOTAL_TOKENS"]) == 30_000_000_000
    # Zero hardcoded secrets
    for secret_key in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL_S3", "HF_TOKEN", "RUNPOD_API_KEY"):
        assert envs.get(secret_key, "") == ""
    run_script = sky["run"]
    assert "trap '_gorgon_on_exit' EXIT TERM INT" in run_script
    assert "--r2-cache-dir" in run_script
    assert "--ckpt-every-minutes" in run_script


def test_self_terminating_process_heartbeat_mode_and_exit_trap(tmp_path: Path) -> None:
    """heartbeat_mode='process' prevents false idle kills on active data jobs while firing EXIT trap immediately (#570)."""
    import stat
    import subprocess
    from scripts.cloud_pod import build_self_terminating_command

    with pytest.raises(ValueError, match="heartbeat_mode"):
        build_self_terminating_command("echo hi", heartbeat_mode="invalid")
    with pytest.raises(ValueError, match="max_runtime_seconds"):
        build_self_terminating_command("echo hi", max_runtime_seconds=-1)

    # Fake runpodctl shim to observe real EXIT-trap pod termination invocations
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    term_log = tmp_path / "terminated.log"
    fake_ctl = bin_dir / "runpodctl"
    fake_ctl.write_text(
        f"#!/bin/sh\necho \"$@\" >> {str(term_log)!r}\nexit 0\n",
        encoding="utf-8",
    )
    fake_ctl.chmod(fake_ctl.stat().st_mode | stat.S_IXUSR)

    hb_file = tmp_path / "hb" / "heartbeat.json"
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "RUNPOD_POD_ID": "pod-data-569",
    }

    # 1. Active process runs 2.5s (> idle_timeout_seconds=1) without writing heartbeat.json itself:
    #    heartbeat_mode='process' must keep it alive, complete rc=0, and trigger EXIT teardown.
    ok_script = build_self_terminating_command(
        "sleep 2.5 && echo DONE_OK",
        local_ckpt_dir=str(tmp_path / "ckpt"),
        heartbeat_file=str(hb_file),
        heartbeat_mode="process",
        idle_timeout_seconds=1,
        verify_terminated=False,
    )
    assert "GORGON_HEARTBEAT_MODE=process" in ok_script
    assert subprocess.run(["bash", "-n"], input=ok_script, text=True, capture_output=True).returncode == 0
    res_ok = subprocess.run(["bash", "-c", ok_script], text=True, capture_output=True, env=env)
    assert res_ok.returncode == 0, res_ok.stderr
    assert "DONE_OK" in res_ok.stdout
    assert "triggering self-termination" not in res_ok.stdout
    assert hb_file.is_file()
    assert "pod delete pod-data-569" in term_log.read_text(encoding="utf-8")

    # 2. Non-zero failure fires EXIT trap immediately and propagates failure exit code
    term_log.unlink()
    t0 = time.monotonic()
    fail_script = build_self_terminating_command(
        "echo FAILING; exit 17",
        local_ckpt_dir=str(tmp_path / "ckpt"),
        heartbeat_file=str(hb_file),
        heartbeat_mode="process",
        idle_timeout_seconds=60,
        verify_terminated=False,
    )
    res_fail = subprocess.run(["bash", "-c", fail_script], text=True, capture_output=True, env=env)
    elapsed = time.monotonic() - t0
    assert res_fail.returncode == 17
    assert elapsed < 3.0, f"Failure teardown hung for {elapsed:.2f}s"
    assert "pod delete pod-data-569" in term_log.read_text(encoding="utf-8")

    # 3. heartbeat_mode='process' without GORGON_HEARTBEAT_FILE (empty string) must still keep
    #    live process alive past idle_timeout_seconds and self-terminate on completion.
    term_log.unlink()
    no_hb_script = build_self_terminating_command(
        "sleep 2.2 && echo NO_HB_OK",
        local_ckpt_dir=str(tmp_path / "ckpt"),
        heartbeat_file="",
        heartbeat_mode="process",
        idle_timeout_seconds=1,
        verify_terminated=False,
    )
    assert subprocess.run(["bash", "-n"], input=no_hb_script, text=True, capture_output=True).returncode == 0
    res_no_hb = subprocess.run(["bash", "-c", no_hb_script], text=True, capture_output=True, env=env)
    assert res_no_hb.returncode == 0, res_no_hb.stderr
    assert "NO_HB_OK" in res_no_hb.stdout
    assert "triggering self-termination" not in res_no_hb.stdout
    assert "pod delete pod-data-569" in term_log.read_text(encoding="utf-8")

    # 4. Hung child process in heartbeat_mode='process' is still bounded by max_runtime_seconds
    term_log.unlink()
    t0 = time.monotonic()
    hung_script = build_self_terminating_command(
        "sleep 30",
        local_ckpt_dir=str(tmp_path / "ckpt"),
        heartbeat_file=str(hb_file),
        heartbeat_mode="process",
        idle_timeout_seconds=1,
        max_runtime_seconds=2,
        verify_terminated=False,
    )
    assert "GORGON_MAX_RUNTIME_SECONDS=2" in hung_script
    assert subprocess.run(["bash", "-n"], input=hung_script, text=True, capture_output=True).returncode == 0
    res_hung = subprocess.run(["bash", "-c", hung_script], text=True, capture_output=True, env=env)
    elapsed = time.monotonic() - t0
    assert elapsed < 6.0, f"max_runtime_seconds failed to bound hung child ({elapsed:.2f}s)"
    assert "runtime=" in res_hung.stdout and "triggering self-termination" in res_hung.stdout
    assert "pod delete pod-data-569" in term_log.read_text(encoding="utf-8")


def test_build_delta_569_offload_command_flags_and_syntax() -> None:
    """build_delta_569_offload_command composes official_docs_stager, Stage A/B AST-FIM packs, merges, and smoke reads (#570)."""
    import subprocess
    from scripts.cloud_pod import build_delta_569_offload_command

    script = build_delta_569_offload_command()
    assert subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode == 0
    for required in (
        "GORGON_HEARTBEAT_MODE=process",
        "GORGON_MAX_RUNTIME_SECONDS=21600",
        "trap '_gorgon_on_exit' EXIT TERM INT",
        "src.data.official_docs_stager",
        "--only-doc-sources",
        "nodejs-docs,nextjs-docs,docker-docs,llvm-docs",
        "--only-sources",
        "stack-github-issues,finepdfs-edu,official-docs",
        "commitpackft,official-docs-anneal",
        "--fim-mode ast",
        "--shard-prefix delta-569-stage1-part-",
        "--shard-prefix delta-569-stage2-part-",
        "--shard-prefix delta-569-stage3-part-",
        "--delta-merge-target",
        "stage1-8k=s3://gorgon-training/data/shards/stage1-8k",
        "stage2-32k=s3://gorgon-training/data/shards/stage2-32k",
        "stage3-64k=s3://gorgon-training/data/shards/stage3-64k",
        "src.data.r2_shard_stream",
        "--verify-uri",
        "--max-cache-shards 2",
        'runpodctl remove pod "$RUNPOD_POD_ID"',
    ):
        assert required in script, f"Missing required fragment {required!r} in delta-569 offload command"

    # Shell metacharacters / spaces in user-supplied URIs or paths must remain safely quoted
    tricky_script = build_delta_569_offload_command(
        r2_bucket_uri="s3://bucket with space/$(id)",
        workspace_dir="/tmp/ws 'quoted' $HOME",
        only_doc_sources="nodejs-docs,nextjs-docs;echo pwn",
    )
    assert subprocess.run(["bash", "-n"], input=tricky_script, text=True, capture_output=True).returncode == 0
    assert "'/tmp/ws '\"'\"'quoted'\"'\"' $HOME'" in tricky_script


def test_build_sft_dpo_delta_569_offload_command_flags_and_syntax() -> None:
    """build_sft_dpo_delta_569_offload_command composes posttrain_delta + --verify in process heartbeat wrapper (#571)."""
    import subprocess
    from scripts.cloud_pod import build_sft_dpo_delta_569_offload_command

    script = build_sft_dpo_delta_569_offload_command()
    assert subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode == 0
    for required in (
        "GORGON_HEARTBEAT_MODE=process",
        "GORGON_MAX_RUNTIME_SECONDS=21600",
        "trap '_gorgon_on_exit' EXIT TERM INT",
        "src.data.posttrain_delta",
        "--sft-sources oasst2 aya_dataset taco_sft",
        "--dpo-sources oasst2 helpsteer2",
        "--tokenizer m12",
        "--tokenizer-uri s3://gorgon-training/tokenizer/tokenizer.json",
        "--sft-out s3://gorgon-training/data/sft/delta-569",
        "--dpo-out s3://gorgon-training/data/dpo/delta-569",
        "--verify",
        'runpodctl remove pod "$RUNPOD_POD_ID"',
    ):
        assert required in script, f"Missing required fragment {required!r} in sft/dpo delta-569 offload command"

    tricky_script = build_sft_dpo_delta_569_offload_command(
        r2_bucket_uri="s3://bucket with space/$(id)",
        workspace_dir="/tmp/ws 'quoted' $HOME",
    )
    assert subprocess.run(["bash", "-n"], input=tricky_script, text=True, capture_output=True).returncode == 0
    assert "'/tmp/ws '\"'\"'quoted'\"'\"' $HOME'" in tricky_script

    with pytest.raises(ValueError, match="sft_sources"):
        build_sft_dpo_delta_569_offload_command(sft_sources=())
    with pytest.raises(ValueError, match="dpo_sources"):
        build_sft_dpo_delta_569_offload_command(dpo_sources=())
    with pytest.raises(ValueError, match="seq_len"):
        build_sft_dpo_delta_569_offload_command(seq_len=0)
    with pytest.raises(ValueError, match="max_runtime_seconds"):
        build_sft_dpo_delta_569_offload_command(max_runtime_seconds=0)


def test_build_rlvr_569_offload_command_flags_and_syntax() -> None:
    """build_rlvr_569_offload_command composes src.data.rlvr_569 + preflight + --verify in process heartbeat wrapper (#572)."""
    import subprocess
    from scripts.cloud_pod import build_rlvr_569_offload_command

    script = build_rlvr_569_offload_command(
        eval_blocklist="/workspace/eval_blocklist.json",
        pull_missing_images=True,
    )
    assert subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode == 0
    for required in (
        "GORGON_HEARTBEAT_MODE=process",
        "GORGON_MAX_RUNTIME_SECONDS=21600",
        "trap '_gorgon_on_exit' EXIT TERM INT",
        "src.data.rlvr_569",
        "--sources swe_rebench_v2 multi_swe_rl swe_gym_env swe_smith_env commit0 ultraterminal",
        "--swe-smith-langs python typescript rust",
        "--out s3://gorgon-training/data/rlvr/0.1.0-569",
        "--eval-blocklist /workspace/eval_blocklist.json",
        "--preflight-engine docker",
        "--preflight-sample-per-stratum 5",
        "--preflight-repeats 2",
        "--pull-missing-images",
        "--verify",
        'runpodctl remove pod "$RUNPOD_POD_ID"',
    ):
        assert required in script, f"Missing required fragment {required!r} in rlvr 0.1.0-569 offload command"

    tricky_script = build_rlvr_569_offload_command(
        r2_bucket_uri="s3://bucket with space/$(id)",
        workspace_dir="/tmp/ws 'quoted' $HOME",
    )
    assert subprocess.run(["bash", "-n"], input=tricky_script, text=True, capture_output=True).returncode == 0
    assert "'/tmp/ws '\"'\"'quoted'\"'\"' $HOME'" in tricky_script

    with pytest.raises(ValueError, match="sources"):
        build_rlvr_569_offload_command(sources=())
    with pytest.raises(ValueError, match="swe_smith_langs"):
        build_rlvr_569_offload_command(swe_smith_langs=())
    with pytest.raises(ValueError, match="preflight_engine"):
        build_rlvr_569_offload_command(preflight_engine="lxc")
    with pytest.raises(ValueError, match="preflight_sample_per_stratum"):
        build_rlvr_569_offload_command(preflight_sample_per_stratum=0)
    with pytest.raises(ValueError, match="preflight_repeats"):
        build_rlvr_569_offload_command(preflight_repeats=1)
    with pytest.raises(ValueError, match="preflight_timeout_s"):
        build_rlvr_569_offload_command(preflight_timeout_s=0.0)
    with pytest.raises(ValueError, match="preflight_timeout_s"):
        build_rlvr_569_offload_command(preflight_timeout_s=float("nan"))
    with pytest.raises(ValueError, match="preflight_timeout_s"):
        build_rlvr_569_offload_command(preflight_timeout_s=float("inf"))
    with pytest.raises(ValueError, match="sources"):
        build_rlvr_569_offload_command(sources=("  ",))
    with pytest.raises(ValueError, match="max_runtime_seconds"):
        build_rlvr_569_offload_command(max_runtime_seconds=0)


def test_launch_cli_process_heartbeat_enforces_max_runtime_seconds(tmp_path: Path) -> None:
    """cloud_pod.py launch enforces a finite max_runtime_seconds in --heartbeat-mode process (#570)."""
    import scripts.cloud_pod as cloud_pod

    captured_docker_args: list[str] = []

    class _FakeClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def get_pods(self) -> list[dict]:
            return []

        def create_pod(self, **kwargs: object) -> dict:
            captured_docker_args.append(str(kwargs.get("docker_args", "")))
            return {"id": "pod-test-rt", "costPerHr": 0.44}

    fake_env = {"RUNPOD_API_KEY": "rk_test"}

    def _run_launch(extra_args: list[str]) -> str:
        captured_docker_args.clear()
        argv = [
            "cloud_pod.py",
            "launch",
            "--name",
            "delta-test",
            "--no-wait",
            "--force-new",
            "--wrap-command",
            "echo run",
            "--heartbeat-mode",
            "process",
            *extra_args,
        ]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(cloud_pod, "load_env", return_value=fake_env),
            mock.patch.object(cloud_pod, "get_ssh_key", return_value="ssh-ed25519 AAAA"),
            mock.patch.object(cloud_pod, "RunPodClient", _FakeClient),
            mock.patch.object(cloud_pod, "LifecycleTracker", return_value=LifecycleTracker(tmp_path / "t.json")),
        ):
            cloud_pod.main()
        assert len(captured_docker_args) == 1
        return captured_docker_args[0]

    # 1. Default finite cap (21600s) when neither --max-runtime-seconds nor --max-runtime-hours is set
    assert "GORGON_MAX_RUNTIME_SECONDS=21600" in _run_launch([])
    # 2. Propagates --max-runtime-hours into in-pod watchdog
    assert "GORGON_MAX_RUNTIME_SECONDS=7200" in _run_launch(["--max-runtime-hours", "2"])
    # 3. Explicit --max-runtime-seconds overrides --max-runtime-hours
    assert "GORGON_MAX_RUNTIME_SECONDS=1800" in _run_launch(
        ["--max-runtime-hours", "2", "--max-runtime-seconds", "1800"]
    )
    # 4. Explicit --max-runtime-seconds 0 is rejected in process mode
    with pytest.raises(SystemExit):
        _run_launch(["--max-runtime-seconds", "0"])


def test_get_gpu_prices_and_prices_cli(capsys: pytest.CaptureFixture[str]) -> None:
    """RunPodClient.get_gpu_prices and `cloud_pod.py prices` report sorted Community vs. Secure rates."""
    import scripts.cloud_pod as cloud_pod

    sample_gpus = [
        {
            "id": "NVIDIA H100 80GB HBM3",
            "displayName": "H100 SXM",
            "memoryInGb": 80,
            "communityPrice": 2.69,
            "securePrice": 4.39,
            "communitySpotPrice": None,
            "secureSpotPrice": None,
        },
        {
            "id": "NVIDIA L40S",
            "displayName": "L40S",
            "memoryInGb": 48,
            "communityPrice": 0.79,
            "securePrice": 1.09,
            "communitySpotPrice": None,
            "secureSpotPrice": None,
        },
    ]

    def fake_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        assert mode == "graphql"
        assert "gpuTypes" in query
        return {"data": {"gpuTypes": sample_gpus}}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=fake_transport)
    all_gpus = client.get_gpu_prices()
    assert [g["displayName"] for g in all_gpus] == ["L40S", "H100 SXM"]

    h100_only = client.get_gpu_prices(gpu_filter="h100")
    assert len(h100_only) == 1
    assert h100_only[0]["id"] == "NVIDIA H100 80GB HBM3"

    class _FakePricesClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def get_gpu_prices(self, gpu_filter: str | None = None, **kwargs: object) -> list[dict]:
            return client.get_gpu_prices(gpu_filter=gpu_filter, **kwargs)  # type: ignore[arg-type]

    with (
        mock.patch.object(sys, "argv", ["cloud_pod.py", "prices", "--filter", "H100", "--gpu-count", "8"]),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "RunPodClient", _FakePricesClient),
    ):
        cloud_pod.main()
    out = capsys.readouterr().out
    assert "H100 SXM" in out
    assert "$2.69" in out
    assert "$21.52" in out
    assert "--cloud-type COMMUNITY" in out

    with (
        mock.patch.object(sys, "argv", ["cloud_pod.py", "prices", "--json"]),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "RunPodClient", _FakePricesClient),
    ):
        cloud_pod.main()
    parsed = json.loads(capsys.readouterr().out)
    assert len(parsed) == 2
    assert parsed[0]["displayName"] == "L40S"


def test_get_gpu_prices_adversarial_edge_cases(capsys: pytest.CaptureFixture[str]) -> None:
    """Adversarial edge cases for RunPodClient.get_gpu_prices and `cloud_pod.py prices`."""
    import scripts.cloud_pod as cloud_pod

    messy_gpus = [
        {
            "id": "NVIDIA Unpriced",
            "displayName": "Unpriced",
            "memoryInGb": "N/A",
            "communityPrice": "N/A",
            "securePrice": None,
            "communitySpotPrice": "0",
            "secureSpotPrice": "N/A",
        },
        {
            "id": "NVIDIA SecureOnly",
            "displayName": "SecureOnly",
            "memoryInGb": 80,
            "communityPrice": "0.0",
            "securePrice": 3.50,
            "communitySpotPrice": 0,
            "secureSpotPrice": None,
        },
        {
            "id": "NVIDIA StringPrice",
            "displayName": "StringPrice",
            "memoryInGb": "48",
            "communityPrice": "1.25",
            "securePrice": "2.00",
            "communitySpotPrice": None,
            "secureSpotPrice": None,
        },
        {
            "id": "NVIDIA NegAndNan",
            "displayName": "NegAndNan",
            "memoryInGb": 0,
            "communityPrice": -2.0,
            "securePrice": float("nan"),
            "communitySpotPrice": False,
            "secureSpotPrice": "inf",
        },
        None,
    ]

    def messy_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        assert mode == "graphql"
        return {"data": {"gpuTypes": messy_gpus}}

    # GraphQL and SDK modes use the GraphQL gpuTypes catalog; REST v2 uses GET /v2/catalog/gpus
    for mode in ("graphql", "sdk"):
        client = RunPodClient(api_key="mock_key", api_mode=mode, transport=messy_transport)
        ordered = client.get_gpu_prices()
        assert [g["displayName"] for g in ordered] == [
            "StringPrice",
            "SecureOnly",
            "NegAndNan",
            "Unpriced",
        ]

    rest_messy_client = RunPodClient(
        api_key="mock_key",
        api_mode="rest",
        transport=lambda mode, path="", method="GET", body=None: {"gpus": messy_gpus},
    )
    assert [g["displayName"] for g in rest_messy_client.get_gpu_prices()] == [
        "StringPrice",
        "SecureOnly",
        "NegAndNan",
        "Unpriced",
    ]

    # CLI rendering handles non-numeric/zero/null prices without crashing and still notes 0 spot GPUs
    class _MessyClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def get_gpu_prices(self, gpu_filter: str | None = None, **kwargs: object) -> list[dict]:
            return RunPodClient(
                api_key="mock_key", api_mode="graphql", transport=messy_transport
            ).get_gpu_prices(gpu_filter=gpu_filter, **kwargs)  # type: ignore[arg-type]

    with (
        mock.patch.object(sys, "argv", ["cloud_pod.py", "prices", "--gpu-count", "8"]),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "RunPodClient", _MessyClient),
    ):
        cloud_pod.main()
    out = capsys.readouterr().out
    assert "$1.25" in out
    assert "$10.00" in out
    assert "$3.50" in out
    assert "0 GPUs with spot pricing" in out

    # --filter matching nothing prints clean empty message in table mode and [] in JSON mode
    with (
        mock.patch.object(sys, "argv", ["cloud_pod.py", "prices", "--filter", "NONEXISTENT_GPU"]),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "RunPodClient", _MessyClient),
    ):
        cloud_pod.main()
    empty_out = capsys.readouterr().out
    assert "No GPUs matched filter" in empty_out
    assert "0 GPUs with spot pricing" not in empty_out

    with (
        mock.patch.object(sys, "argv", ["cloud_pod.py", "prices", "--filter", "NONEXISTENT_GPU", "--json"]),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "RunPodClient", _MessyClient),
    ):
        cloud_pod.main()
    assert json.loads(capsys.readouterr().out) == []

    # Empty gpuTypes and null GraphQL data payload do not crash
    for payload in ({"data": {"gpuTypes": []}}, {"data": None}):
        empty_client = RunPodClient(
            api_key="mock_key",
            api_mode="graphql",
            transport=lambda _m, **_kw: payload,
        )
        assert empty_client.get_gpu_prices() == []

    # Active positive spot price suppresses the 0-spot-GPUs notice
    class _SpotClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def get_gpu_prices(self, gpu_filter: str | None = None, **_kwargs: object) -> list[dict]:
            return [
                {
                    "id": "NVIDIA H100",
                    "displayName": "H100",
                    "memoryInGb": 80,
                    "communityPrice": 2.69,
                    "securePrice": 4.39,
                    "communitySpotPrice": 1.99,
                    "secureSpotPrice": None,
                }
            ]

    with (
        mock.patch.object(sys, "argv", ["cloud_pod.py", "prices"]),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "RunPodClient", _SpotClient),
    ):
        cloud_pod.main()
    spot_out = capsys.readouterr().out
    assert "H100" in spot_out
    assert "0 GPUs with spot pricing" not in spot_out


def test_stock_downselection_prices_and_launch_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prices --in-stock` and `launch --fallback-templates` / `--check-stock` down-select in-stock GPUs."""
    import scripts.cloud_pod as cloud_pod
    from scripts.cloud_pod import is_gpu_in_stock, select_in_stock_candidate

    catalog_by_count = {
        8: [
            {
                "id": "NVIDIA H100 80GB HBM3",
                "displayName": "H100 SXM",
                "memoryInGb": 80,
                "communityPrice": 2.69,
                "securePrice": 4.39,
                "communityLowest": {"stockStatus": None, "uninterruptablePrice": None},
                "secureLowest": {"stockStatus": "Low", "uninterruptablePrice": 4.39},
            },
            {
                "id": "NVIDIA A100-SXM4-80GB",
                "displayName": "A100 SXM",
                "memoryInGb": 80,
                "communityPrice": 1.39,
                "securePrice": 2.19,
                "communityLowest": {"stockStatus": None, "uninterruptablePrice": None},
                "secureLowest": {"stockStatus": "Low", "uninterruptablePrice": 2.19},
            },
        ],
        4: [
            {
                "id": "NVIDIA H100 80GB HBM3",
                "displayName": "H100 SXM",
                "memoryInGb": 80,
                "communityPrice": 2.69,
                "securePrice": 4.39,
                "communityLowest": {"stockStatus": None, "uninterruptablePrice": None},
                "secureLowest": {"stockStatus": "Medium", "uninterruptablePrice": 4.39},
            },
            {
                "id": "NVIDIA A100-SXM4-80GB",
                "displayName": "A100 SXM",
                "memoryInGb": 80,
                "communityPrice": 1.39,
                "securePrice": 2.19,
                "communityLowest": {"stockStatus": "Low", "uninterruptablePrice": 1.39},
                "secureLowest": {"stockStatus": "Low", "uninterruptablePrice": 2.19},
            },
        ],
    }

    def stock_transport(mode: str, query: str = "", variables: dict | None = None) -> dict:
        assert mode == "graphql"
        cnt = int((variables or {}).get("gpuCount", 1))
        return {"data": {"gpuTypes": catalog_by_count.get(cnt, [])}}

    client = RunPodClient(api_key="mock_key", api_mode="graphql", transport=stock_transport)

    # 1. `get_gpu_prices(..., in_stock_only=True)` filters down accurately per cloud tier & gpu_count
    assert client.get_gpu_prices(gpu_count=8, cloud_type="COMMUNITY", in_stock_only=True) == []
    comm_4x = client.get_gpu_prices(gpu_count=4, cloud_type="COMMUNITY", in_stock_only=True)
    assert [g["displayName"] for g in comm_4x] == ["A100 SXM"]
    sec_4x = client.get_gpu_prices(gpu_count=4, cloud_type="SECURE", in_stock_only=True)
    assert [g["displayName"] for g in sec_4x] == ["A100 SXM", "H100 SXM"]
    assert is_gpu_in_stock(catalog_by_count[4][0], cloud_type="COMMUNITY") is False
    assert is_gpu_in_stock(catalog_by_count[4][0], cloud_type="SECURE") is True

    # 2. `select_in_stock_candidate` skips out-of-stock 8x Community candidates and selects 4x A100 SXM
    candidates = [
        {"template": "8x-h100-sxm", "gpu": "NVIDIA H100 80GB HBM3", "gpu_count": 8, "approx_hourly_cost": 31.12},
        {"template": "8x-a100-sxm4", "gpu": "NVIDIA A100-SXM4-80GB", "gpu_count": 8, "approx_hourly_cost": 19.92},
        {"template": "4x-a100-sxm4", "gpu": "NVIDIA A100-SXM4-80GB", "gpu_count": 4, "approx_hourly_cost": 9.96},
    ]
    selected, checked = select_in_stock_candidate(client, candidates, cloud_type="COMMUNITY")
    assert selected is not None
    assert selected["template"] == "4x-a100-sxm4"
    assert selected["gpu_count"] == 4
    assert selected["stock_status"] == "Low"
    assert selected["approx_hourly_cost"] == pytest.approx(5.56)
    assert [c["in_stock"] for c in checked] == [False, False, True]

    # 3. `launch --fallback-templates` down-selects to 4x-a100-sxm4 and injects GORGON_GPU_COUNT=4
    created_calls: list[dict] = []

    class _FallbackClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def get_pods(self) -> list[dict]:
            return []

        def get_gpu_prices(self, gpu_filter: str | None = None, **kwargs: object) -> list[dict]:
            return client.get_gpu_prices(gpu_filter=gpu_filter, **kwargs)  # type: ignore[arg-type]

        def create_pod(self, **kwargs: object) -> dict:
            created_calls.append(kwargs)
            return {"id": "pod-fallback-4x", "costPerHr": 5.56}

    with (
        mock.patch.object(
            sys,
            "argv",
            [
                "cloud_pod.py",
                "launch",
                "--template",
                "8x-h100-sxm",
                "--fallback-templates",
                "8x-a100-sxm4,4x-a100-sxm4",
                "--cloud-type",
                "COMMUNITY",
                "--name",
                "stage1-auto",
                "--no-wait",
                "--force-new",
            ],
        ),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "get_ssh_key", return_value="ssh-ed25519 AAAA"),
        mock.patch.object(cloud_pod, "RunPodClient", _FallbackClient),
        mock.patch.object(cloud_pod, "LifecycleTracker", return_value=LifecycleTracker(tmp_path / "t.json")),
    ):
        cloud_pod.main()

    out = capsys.readouterr().out
    assert "Skipping out-of-stock candidate '8x-h100-sxm'" in out
    assert "Skipping out-of-stock candidate '8x-a100-sxm4'" in out
    assert "Selected in-stock candidate '4x-a100-sxm4'" in out
    assert len(created_calls) == 1
    assert created_calls[0]["gpu_type_id"] == "NVIDIA A100-SXM4-80GB"
    assert created_calls[0]["gpu_count"] == 4
    assert created_calls[0]["env"]["GORGON_GPU_COUNT"] == "4"
    assert created_calls[0]["env"]["GORGON_HOURLY_RATE_USD"] == "5.56"

    # 4. `launch --check-stock` fails fast without calling create_pod when nothing is in stock
    created_calls.clear()
    with (
        mock.patch.object(
            sys,
            "argv",
            [
                "cloud_pod.py",
                "launch",
                "--template",
                "8x-h100-sxm",
                "--cloud-type",
                "COMMUNITY",
                "--check-stock",
                "--no-wait",
                "--force-new",
            ],
        ),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "get_ssh_key", return_value="ssh-ed25519 AAAA"),
        mock.patch.object(cloud_pod, "RunPodClient", _FallbackClient),
        mock.patch.object(cloud_pod, "LifecycleTracker", return_value=LifecycleTracker(tmp_path / "t2.json")),
    ):
        with pytest.raises(SystemExit, match="No requested GPU candidates are currently in stock"):
            cloud_pod.main()
    assert created_calls == []


# ─────────────────────────────────────────────────────────────────────────────
# 10. RunPod REST API v2 Migration (#587)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw_url", "expected_url"),
    [
        ("https://api.runpod.io", "https://api.runpod.io/v2/pods"),
        ("https://api.runpod.io/v2", "https://api.runpod.io/v2/pods"),
        ("https://api.runpod.io/v2/", "https://api.runpod.io/v2/pods"),
        ("https://rest.runpod.io", "https://api.runpod.io/v2/pods"),
        ("https://rest.runpod.io/v1", "https://api.runpod.io/v2/pods"),
        ("https://rest.runpod.io:443/v1", "https://api.runpod.io/v2/pods"),
        ("https://api.runpod.io/graphql", "https://api.runpod.io/v2/pods"),
        ("https://proxy.example.com/runpod/v2", "https://proxy.example.com/runpod/v2/pods"),
    ],
)
def test_rest_v2_default_mode_and_base_url_normalization(raw_url: str, expected_url: str) -> None:
    """#587: Default RunPodClient uses REST API v2 with normalized base URL and Bearer auth header."""
    captured_reqs: list[object] = []

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps({"pods": [], "pagination": {"nextCursor": None}}).encode("utf-8")

    def fake_urlopen(req, timeout=30):
        captured_reqs.append(req)
        return _FakeResp()

    client = RunPodClient(api_key="rk_test_v2", api_url=raw_url)
    assert client.api_mode == "rest"
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert client.get_pods() == []

    assert len(captured_reqs) == 1
    req = captured_reqs[0]
    assert req.full_url == expected_url  # type: ignore[attr-defined]
    assert req.get_header("Authorization") == "Bearer rk_test_v2"  # type: ignore[attr-defined]


def test_rest_v2_create_pod_args_stop_at_and_strict_validation(tmp_path: Path) -> None:
    """#587: POST /v2/pods serializes args + stopAt, validates inputs before HTTP, and wires --max-runtime-hours."""
    from datetime import datetime, timezone
    import scripts.cloud_pod as cloud_pod

    captured: list[tuple[str, str, dict]] = []

    def rest_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        captured.append((method, path, dict(body or {})))
        return {"id": "pod-v2-1", "status": "RUNNING", "costPerHr": 0.40}

    client = RunPodClient(api_key="rk_test", transport=rest_transport)

    # 1. Valid string docker_args -> args list, RFC 3339 stopAt serialized
    res = client.create_pod(
        name="gorgon-v2",
        image_name="pytorch/pytorch:2.6.0",
        gpu_type_id="NVIDIA A40",
        docker_args="bash -c 'echo hello'",
        stop_at="2026-12-27T18:30:00Z",
    )
    assert res["id"] == "pod-v2-1"
    assert len(captured) == 1
    method, path, body = captured[0]
    assert method == "POST" and path == "v2/pods"
    assert body["args"] == ["bash", "-c", "echo hello"]
    assert "dockerArgs" not in body
    assert body["stopAt"] == "2026-12-27T18:30:00Z"

    # 2. List docker_args passes directly to args
    client.create_pod(
        name="gorgon-v2-list",
        image_name="pytorch/pytorch:2.6.0",
        gpu_type_id="NVIDIA A40",
        docker_args=["python3", "-m", "scripts.train"],
    )
    assert captured[1][2]["args"] == ["python3", "-m", "scripts.train"]

    # 3. Strict pre-flight validation fails fast without calling transport
    calls_before = len(captured)
    invalid_cases = [
        {"name": "   ", "image_name": "img", "gpu_type_id": "GPU"},
        {"name": "ok", "image_name": "", "gpu_type_id": "GPU"},
        {"name": "ok", "image_name": "img", "gpu_type_id": " "},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "gpu_count": 0},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "cloud_type": "SPOT"},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "volume_in_gb": -1},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "container_disk_in_gb": 0},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "stop_at": "2026-12-27T18:30:00"},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "stop_at": "2026-12-27"},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "stop_at": "20261227T183000Z"},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "stop_at": "2026-W52-7T18:30:00Z"},
        {"name": "ok", "image_name": "img", "gpu_type_id": "GPU", "stop_at": "not-a-date"},
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            client.create_pod(**kwargs)  # type: ignore[arg-type]
    assert len(captured) == calls_before

    # 4. CLI launch --max-runtime-hours computes UTC RFC 3339 stopAt and defaults to api_mode='rest'
    seen_init: dict[str, object] = {}
    seen_create: dict[str, object] = {}

    class _CapturingClient:
        def __init__(self, **kwargs: object) -> None:
            seen_init.update(kwargs)

        def get_pods(self) -> list[dict]:
            return []

        def create_pod(self, **kwargs: object) -> dict:
            seen_create.update(kwargs)
            return {"id": "pod-v2-cli", "status": "RUNNING", "costPerHr": 0.40}

    before = datetime.now(timezone.utc)
    with (
        mock.patch.object(
            sys,
            "argv",
            [
                "cloud_pod.py",
                "launch",
                "--template",
                "a40",
                "--name",
                "gorgon-v2",
                "--max-runtime-hours",
                "2.5",
                "--no-wait",
            ],
        ),
        mock.patch.object(cloud_pod, "load_env", return_value={"RUNPOD_API_KEY": "rk_test"}),
        mock.patch.object(cloud_pod, "get_ssh_key", return_value="ssh-ed25519 AAAA"),
        mock.patch.object(cloud_pod, "RunPodClient", _CapturingClient),
        mock.patch.object(cloud_pod, "LifecycleTracker", return_value=LifecycleTracker(tmp_path / "t.json")),
    ):
        cloud_pod.main()

    assert seen_init["api_mode"] == "rest"
    stop_at_str = str(seen_create["stop_at"])
    assert stop_at_str.endswith("Z")
    parsed_stop = datetime.fromisoformat(stop_at_str.replace("Z", "+00:00"))
    delta_hours = (parsed_stop - before).total_seconds() / 3600.0
    assert 2.45 <= delta_hours <= 2.55


def test_rest_v2_get_pods_pagination_cycle_guard_404_and_status_normalization(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#587: GET /v2/pods cursor pagination + cycle guard, GET /v2/pods/{id} 404 -> None, and v2 status normalization."""
    from scripts.cloud_pod import find_active_pod_by_name, verify_pod_terminated

    # 1. Multi-page cursor pagination
    seen_paths: list[str] = []

    def paged_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        assert mode == "rest" and method == "GET"
        seen_paths.append(path)
        if path == "v2/pods":
            return {
                "pods": [{"id": "pod-1", "name": "run-1", "status": "RUNNING", "gpuTypeId": "NVIDIA A40"}],
                "pagination": {"nextCursor": "cur-2"},
            }
        if path == "v2/pods?cursor=cur-2":
            return {
                "pods": [{"id": "pod-2", "name": "run-2", "status": "STOPPED", "gpuTypeId": "NVIDIA L40S"}],
                "pagination": {"nextCursor": None},
            }
        raise AssertionError(f"Unexpected path: {path}")

    client = RunPodClient(api_key="rk_test", transport=paged_transport)
    pods = client.get_pods()
    assert [p["id"] for p in pods] == ["pod-1", "pod-2"]
    assert seen_paths == ["v2/pods", "v2/pods?cursor=cur-2"]

    # 2. Cycle guard stops if nextCursor repeats
    cycle_calls = 0

    def cyclic_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        nonlocal cycle_calls
        cycle_calls += 1
        return {"pods": [{"id": f"pod-{cycle_calls}"}], "pagination": {"nextCursor": "loop-cur"}}

    cyclic_client = RunPodClient(api_key="rk_test", transport=cyclic_transport)
    assert len(cyclic_client.get_pods()) == 2
    assert cycle_calls == 2

    # 3. GET /v2/pods/{id} returns None on HTTP 404
    def missing_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        raise RuntimeError(f"REST request GET https://api.runpod.io/{path} failed with HTTP 404: not found")

    missing_client = RunPodClient(api_key="rk_test", transport=missing_transport)
    assert missing_client.get_pod("missing-id") is None

    # 4. REST v2 `status` field (no `desiredStatus`) drives lifecycle helpers and CLI output
    assert find_active_pod_by_name(client, "run-1")["id"] == "pod-1"  # type: ignore[index]
    assert find_active_pod_by_name(client, "run-2") is None

    v2_states = iter([{"id": "p-v2", "status": "RUNNING"}, {"id": "p-v2", "status": "TERMINATED"}])
    term_client = RunPodClient(
        api_key="rk_test",
        transport=lambda _m, **_kw: next(v2_states),
    )
    assert verify_pod_terminated(term_client, "p-v2", retries=2, delay_seconds=0.0) is True

    tracker = LifecycleTracker(tmp_path / "tracker.json")
    tracker.track_pod(pod_id="p-watch", cost_per_hr=0.40, max_budget_usd=10.0)
    watch_client = RunPodClient(
        api_key="rk_test",
        transport=lambda _m, **_kw: {"id": "p-watch", "status": "RUNNING", "costPerHr": 0.40, "uptimeSeconds": 120},
    )
    assert watch_pod(watch_client, tracker, "p-watch", once=True) == 0

    with mock.patch("scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "rk_test"}), mock.patch.object(
        RunPodClient,
        "get_pod",
        return_value={"id": "p-v2-status", "name": "v2-run", "status": "RUNNING", "costPerHr": 0.40, "gpuTypeId": "NVIDIA A40"},
    ):
        with mock.patch("sys.argv", ["cloud_pod.py", "status", "p-v2-status"]):
            main()
    status_out = capsys.readouterr().out
    assert "Status:             RUNNING" in status_out
    assert "GPU:                NVIDIA A40" in status_out


def test_rest_v2_catalog_gpus_normalization_filtering_and_stock() -> None:
    """#587: GET /v2/catalog/gpus normalizes live v2 schema, filters by count/tier/stock, and supports pagination."""
    from scripts.cloud_pod import select_in_stock_candidate

    seen_paths: list[str] = []
    v2_page_1 = {
        "gpus": [
            {
                "id": "NVIDIA H100 80GB HBM3",
                "name": "H100 SXM",
                "manufacturer": "NVIDIA",
                "memory": 80,
                "community": True,
                "secure": True,
                "maxCount": {"community": 1, "secure": 8},
                "price": {"community": 2.69, "secure": 4.39, "serverless": 5.89},
            },
            {
                "id": "NVIDIA A100-SXM4-80GB",
                "name": "A100 SXM",
                "manufacturer": "NVIDIA",
                "memory": 80,
                "community": True,
                "secure": True,
                "maxCount": {"community": 8, "secure": 8},
                "price": {"community": 1.39, "secure": 2.19},
            },
        ],
        "pagination": {"nextCursor": "gpu-page-2"},
    }
    v2_page_2 = {
        "gpus": [
            {
                "id": "NVIDIA H100 NVL",
                "name": "H100 NVL",
                "manufacturer": "NVIDIA",
                "memory": 94,
                "community": True,
                "secure": True,
                "maxCount": {"community": 10, "secure": 8},
                "price": {"community": 2.59, "secure": 3.19},
            },
        ],
        "pagination": {"nextCursor": None},
    }

    def v2_catalog_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        assert mode == "rest" and method == "GET"
        assert path.startswith("v2/catalog/gpus")
        seen_paths.append(path)
        if "cursor=gpu-page-2" in path:
            return v2_page_2
        return v2_page_1

    client = RunPodClient(api_key="rk_test", transport=v2_catalog_transport)

    # 1. Filtered 4x COMMUNITY in-stock: H100 SXM (maxCount.community=1) excluded, H100 NVL (maxCount.community=10) included
    h100_comm_4x = client.get_gpu_prices(
        gpu_filter="H100",
        gpu_count=4,
        cloud_type="COMMUNITY",
        in_stock_only=True,
    )
    assert [g["displayName"] for g in h100_comm_4x] == ["H100 NVL"]
    assert h100_comm_4x[0]["memoryInGb"] == 94
    assert h100_comm_4x[0]["communityPrice"] == 2.59
    assert h100_comm_4x[0]["securePrice"] == 3.19
    assert any("gpuCount=4" in p and "cloudType=COMMUNITY" in p and "inStock=true" in p for p in seen_paths)

    # 2. Filtered 4x SECURE in-stock: both H100 NVL ($3.19) and H100 SXM ($4.39) available and sorted ascending
    h100_sec_4x = client.get_gpu_prices(
        gpu_filter="H100",
        gpu_count=4,
        cloud_type="SECURE",
        in_stock_only=True,
    )
    assert [g["displayName"] for g in h100_sec_4x] == ["H100 NVL", "H100 SXM"]

    # 3. select_in_stock_candidate works seamlessly over REST v2 catalog
    selected, checked = select_in_stock_candidate(
        client,
        [
            {"template": "4x-h100-sxm", "gpu": "NVIDIA H100 80GB HBM3", "gpu_count": 4, "approx_hourly_cost": 15.56},
            {"template": "4x-a100-sxm4", "gpu": "NVIDIA A100-SXM4-80GB", "gpu_count": 4, "approx_hourly_cost": 9.96},
        ],
        cloud_type="COMMUNITY",
    )
    assert selected is not None
    assert selected["template"] == "4x-a100-sxm4"
    assert selected["approx_hourly_cost"] == pytest.approx(5.56)
    assert [c["in_stock"] for c in checked] == [False, True]


def test_rest_v2_adversarial_edge_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """#587: Adversarial edge cases — api_mode validation, 404 vs pod-404 500, wrapped args, inline teardown, mixed-tier cache, null machine."""
    import shlex
    from scripts.cloud_pod import (
        RunPodHTTPError,
        build_self_terminating_command,
        select_in_stock_candidate,
    )

    # 1. api_mode normalization & rejection of invalid modes (no silent GraphQL fallback)
    assert RunPodClient(api_key="rk", api_mode="").api_mode == "rest"
    assert RunPodClient(api_key="rk", api_mode=" REST ").api_mode == "rest"
    with pytest.raises(ValueError, match="api_mode must be one of"):
        RunPodClient(api_key="rk", api_mode="invalid")

    # 2. HTTP 500 on a pod ID containing "404" must raise, not return None
    def err_500_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        raise RunPodHTTPError(
            f"REST request GET https://api.runpod.io/{path} failed with HTTP 500: boom",
            status_code=500,
        )

    err_client = RunPodClient(api_key="rk", transport=err_500_transport)
    with pytest.raises(RunPodHTTPError, match="HTTP 500"):
        err_client.get_pod("pod-404-abc")

    # 3. Enveloped {"pod": {...}} response from POST /v2/pods + wrapped command args round-trip
    wrapped = build_self_terminating_command("echo 'hi $USER'", idle_timeout_seconds=60)
    captured_bodies: list[dict] = []

    def envelope_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        captured_bodies.append(dict(body or {}))
        return {"pod": {"id": "pod-env-1", "status": "RUNNING", "costPerHr": 0.40}}

    env_client = RunPodClient(api_key="rk", transport=envelope_transport)
    created = env_client.create_pod(
        name="env-test",
        image_name="pytorch/pytorch:2.6.0",
        gpu_type_id="NVIDIA A40",
        docker_args=f"bash -c {shlex.quote(wrapped)}",
    )
    assert created["id"] == "pod-env-1"
    assert captured_bodies[0]["args"] == ["bash", "-c", wrapped]

    # 4. Inline Python teardown block inside build_self_terminating_command compiles & calls REST v2
    py_start = wrapped.index("<<'PYEOF'")
    py_body = wrapped[wrapped.index("\n", py_start) + 1 : wrapped.index("\nPYEOF\n")]
    code_obj = compile(py_body, "<gorgon-teardown>", "exec")
    teardown_reqs: list[tuple[str, str, str]] = []

    class _TeardownResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(self._payload).encode("utf-8")

    def fake_teardown_urlopen(req, timeout=20):
        teardown_reqs.append((req.get_method(), req.full_url, req.get_header("Authorization")))
        if req.get_method() == "DELETE":
            return _TeardownResp({})
        return _TeardownResp({"pod": {"id": "pod-self-1", "status": "TERMINATED"}})

    with mock.patch.dict(
        os.environ,
        {"RUNPOD_POD_ID": "pod-self-1", "RUNPOD_API_KEY": "rk_self", "GORGON_CTL_OK": "0", "GORGON_VERIFY_TERMINATED": "1"},
    ), mock.patch("urllib.request.urlopen", side_effect=fake_teardown_urlopen):
        exec(code_obj, {})
    assert teardown_reqs == [
        ("DELETE", "https://api.runpod.io/v2/pods/pod-self-1", "Bearer rk_self"),
        ("GET", "https://api.runpod.io/v2/pods/pod-self-1", "Bearer rk_self"),
    ]

    # 4b. Inline teardown URL-encodes pod_id and tolerates HTTP 404 on both DELETE and GET
    teardown_404_reqs: list[tuple[str, str]] = []

    def fake_teardown_404_urlopen(req, timeout=20):
        import urllib.error

        teardown_404_reqs.append((req.get_method(), req.full_url))
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=None)

    with mock.patch.dict(
        os.environ,
        {"RUNPOD_POD_ID": "pod/self?x=1", "RUNPOD_API_KEY": "rk_self", "GORGON_CTL_OK": "0", "GORGON_VERIFY_TERMINATED": "1"},
    ), mock.patch("urllib.request.urlopen", side_effect=fake_teardown_404_urlopen):
        exec(code_obj, {})
    assert teardown_404_reqs == [
        ("DELETE", "https://api.runpod.io/v2/pods/pod%2Fself%3Fx%3D1"),
        ("GET", "https://api.runpod.io/v2/pods/pod%2Fself%3Fx%3D1"),
    ]
    assert "[gorgon-teardown] pod=pod/self?x=1 status=TERMINATED" in capsys.readouterr().out

    # 4c. get_pod(), pod_action(), and terminate_pod() reject blank/non-string pod_id before dispatch
    called_on_invalid: list[str] = []

    def fail_if_called_transport(mode: str, **kwargs: Any) -> dict:
        called_on_invalid.append(mode)
        raise AssertionError("Transport must not be called for invalid pod_id")

    for mode in ("rest", "graphql"):
        guard_client = RunPodClient(api_key="rk", api_mode=mode, transport=fail_if_called_transport)
        for bad_id in ("", "   ", None):
            with pytest.raises(ValueError, match="pod_id must be a non-empty string"):
                guard_client.get_pod(bad_id)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="pod_id must be a non-empty string"):
                guard_client.pod_action(bad_id, "stop")  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="pod_id must be a non-empty string"):
                guard_client.terminate_pod(bad_id)  # type: ignore[arg-type]
    assert called_on_invalid == []

    # 5. select_in_stock_candidate does not reuse COMMUNITY-filtered catalog for SECURE candidate of same gpu_count
    def tier_specific_transport(mode: str, path: str = "", method: str = "GET", body: dict | None = None) -> dict:
        if "cloudType=COMMUNITY" in path:
            return {"gpus": []}
        if "cloudType=SECURE" in path:
            return {
                "gpus": [
                    {
                        "id": "NVIDIA A100-SXM4-80GB",
                        "name": "A100 SXM",
                        "memory": 80,
                        "community": False,
                        "secure": True,
                        "maxCount": {"community": 0, "secure": 4},
                        "price": {"community": None, "secure": 2.19},
                    }
                ]
            }
        return {"gpus": []}

    tier_client = RunPodClient(api_key="rk", transport=tier_specific_transport)
    sel, _ = select_in_stock_candidate(
        tier_client,
        [
            {"template": "4x-a100-comm", "gpu": "NVIDIA A100-SXM4-80GB", "gpu_count": 4, "cloud_type": "COMMUNITY"},
            {"template": "4x-a100-sec", "gpu": "NVIDIA A100-SXM4-80GB", "gpu_count": 4, "cloud_type": "SECURE"},
        ],
    )
    assert sel is not None and sel["template"] == "4x-a100-sec"

    # 6. Null machine & costPerHr do not crash watch_pod or status CLI
    null_pod = {"id": "p-null", "name": "null-m", "status": "RUNNING", "costPerHr": None, "machine": None}
    tracker = LifecycleTracker(tmp_path / "null_tracker.json")
    tracker.track_pod(pod_id="p-null", cost_per_hr=0.40, max_budget_usd=10.0)
    null_client = RunPodClient(api_key="rk", transport=lambda _m, **_kw: null_pod)
    assert watch_pod(null_client, tracker, "p-null", once=True) == 0

    with mock.patch("scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "rk"}), mock.patch.object(
        RunPodClient, "get_pod", return_value=null_pod
    ):
        with mock.patch("sys.argv", ["cloud_pod.py", "status", "p-null"]):
            main()
    assert "Status:             RUNNING" in capsys.readouterr().out




