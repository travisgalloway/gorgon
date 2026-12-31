"""Unit and synthetic local-server tests for `src.train.rollout_client` (#608)."""

from __future__ import annotations

import http.server
import json
import os
import socket
import socketserver
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.rlvr import collate_rollouts
from src.train.grpo import align_rollout_routing_for_training
from src.train.mvp_rlvr import MVPRLVRPlan
from src.train.rollout_client import (
    RolloutClient,
    RolloutServerError,
    resolve_rollout_weight_dir,
    validate_rollout_endpoint,
)


class _SyntheticRlvrState:
    def __init__(self) -> None:
        self.sleeping = False
        self.policy_version = 0
        self.last_weights_path: str | None = None
        self.cache_evictions = 0
        self.sleep_calls = 0
        self.wake_calls = 0
        self.reload_calls = 0


def _make_handler(state: _SyntheticRlvrState):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                self._send(
                    200,
                    {
                        "status": "sleeping" if state.sleeping else "ok",
                        "sleeping": state.sleeping,
                        "policy_version": state.policy_version,
                    },
                )
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if self.path == "/v1/admin/sleep":
                state.sleeping = True
                state.cache_evictions += 1
                state.sleep_calls += 1
                self._send(
                    200,
                    {
                        "status": "sleeping",
                        "sleeping": True,
                        "policy_version": state.policy_version,
                    },
                )
                return

            if self.path == "/v1/admin/wake":
                state.wake_calls += 1
                if "weights_path" in body and body["weights_path"]:
                    state.last_weights_path = str(body["weights_path"])
                if "policy_version" in body and body["policy_version"] is not None:
                    state.policy_version = int(body["policy_version"])
                state.sleeping = False
                self._send(
                    200,
                    {
                        "status": "ok",
                        "sleeping": False,
                        "policy_version": state.policy_version,
                    },
                )
                return

            if self.path == "/v1/admin/reload_weights":
                state.reload_calls += 1
                wp = body.get("weights_path")
                if not wp or not Path(wp).exists():
                    self._send(400, {"error": f"missing weights_path: {wp}"})
                    return
                state.last_weights_path = str(wp)
                state.policy_version = int(body["policy_version"])
                state.cache_evictions += 1
                state.sleeping = False
                self._send(
                    200,
                    {
                        "status": "ok",
                        "policy_version": state.policy_version,
                        "cache_evicted": True,
                    },
                )
                return

            if self.path == "/v1/rlvr/rollout_group":
                if state.sleeping:
                    self._send(
                        503,
                        {
                            "error": "rollout engine is sleeping; call /v1/admin/wake first",
                            "sleeping": True,
                        },
                    )
                    return
                prompt_ids = body["prompt_ids"]
                g = int(body["group_size"])
                max_new = int(body["max_new_tokens"])
                lanes = []
                for lane in range(g):
                    gen_len = max(1, max_new - (lane % 2))
                    toks = [10 + lane + i for i in range(gen_len)]
                    lps = [-0.5 - 0.1 * i for i in range(gen_len)]
                    lanes.append(
                        {
                            "token_ids": toks,
                            "token_logps": lps,
                            "seq_logp": float(sum(lps)),
                            "finish_reason": "stop" if gen_len < max_new else "length",
                        }
                    )
                routing = None
                if body.get("return_routing"):
                    n_layers = 2
                    top_k = 2
                    seq_len = len(prompt_ids) + max_new - 1
                    data = [
                        (layer + lane + pos + k) % 4
                        for layer in range(n_layers)
                        for lane in range(g)
                        for pos in range(seq_len)
                        for k in range(top_k)
                    ]
                    routing = {
                        "n_layers": n_layers,
                        "group_size": g,
                        "seq_len": seq_len,
                        "top_k": top_k,
                        "data": data,
                    }
                self._send(
                    200,
                    {
                        "policy_version": state.policy_version,
                        "prompt_prefill_count": 1,
                        "lanes": lanes,
                        "routing": routing,
                    },
                )
                return

            self._send(404, {"error": f"unknown path {self.path}"})

    return _Handler


def test_validate_endpoint_and_resolve_weight_dir(tmp_path: Path):
    assert validate_rollout_endpoint("http://127.0.0.1:8080") == "http://127.0.0.1:8080"
    assert validate_rollout_endpoint("unix:///tmp/gorgon.sock") == "unix:///tmp/gorgon.sock"
    for bad in ("", "ftp://localhost:8080", "unix://", "localhost:8080"):
        with pytest.raises(ValueError):
            validate_rollout_endpoint(bad)

    explicit = tmp_path / "custom_sync"
    assert resolve_rollout_weight_dir(explicit) == explicit
    assert explicit.is_dir()

    # Extremely high min_shm_free_bytes forces fallback to tempdir cleanly.
    fallback = resolve_rollout_weight_dir(None, min_shm_free_bytes=10**18)
    assert fallback.is_dir()
    assert fallback.name == "gorgon-policy-sync"


def test_rollout_client_http_lifecycle_and_collate_rollouts(tmp_path: Path):
    state = _SyntheticRlvrState()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = RolloutClient(f"http://{host}:{port}")
        assert client.healthz()["status"] == "ok"

        prompt_ids = [1, 2, 3, 4]
        res = client.rollout_group(
            prompt_ids,
            group_size=4,
            max_new_tokens=5,
            temperature=0.8,
            top_k=16,
            return_logprobs=True,
            return_routing=True,
        )
        assert res.policy_version == 0
        assert res.prompt_prefill_count == 1
        assert len(res.completions) == 4
        assert res.seq_logp.shape == (4,)
        assert res.recorded_routing is not None
        assert len(res.recorded_routing) == 2

        # Plug directly into align_rollout_routing_for_training and collate_rollouts.
        rollouts = [(prompt_ids, g) for g in res.completions]
        adv = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32)
        mb_in, mb_tgt, mb_mask, _ = collate_rollouts(rollouts, adv)
        aligned = align_rollout_routing_for_training(
            res.recorded_routing, seq_len=mb_in.shape[1], top_k=2
        )
        assert len(aligned) == 2
        assert aligned[0].shape == (4, mb_in.shape[1], 2)
        mb = collate_rollouts(
            rollouts,
            adv,
            old_logp=res.seq_logp.astype(np.float32),
            replay_routing=aligned,
        )
        assert len(mb) == 7
        assert mb[5].shape == (4,)
        assert len(mb[6]) == 2

        # Atomic weight export + reload bumps policy_version and prunes stale files.
        sync_dir = tmp_path / "sync"

        def _fake_save(path: str) -> None:
            Path(path).write_bytes(b"fake-safetensors")
            Path(f"{path}.config.json").write_text("{}", encoding="utf-8")

        w1 = client.export_and_sync_weights(_fake_save, sync_dir, policy_version=1)
        assert w1.exists()
        assert state.policy_version == 1
        assert state.cache_evictions == 1

        w2 = client.export_and_sync_weights(_fake_save, sync_dir, policy_version=2)
        assert w2.exists()
        assert not w1.exists()
        assert state.policy_version == 2

        # Sleep -> 503 Service Unavailable -> Wake -> resumes.
        client.sleep()
        with pytest.raises(RolloutServerError) as exc_info:
            client.rollout_group(prompt_ids, group_size=2, max_new_tokens=3)
        assert exc_info.value.status == 503

        client.export_and_sync_weights(
            _fake_save, sync_dir, policy_version=3, colocated_sleep=True
        )
        res_after = client.rollout_group(
            prompt_ids, group_size=2, max_new_tokens=3, return_routing=False
        )
        assert res_after.policy_version == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX unavailable")
def test_rollout_client_unix_domain_socket():
    import tempfile

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="grlvr_") as td:
        sock_path = Path(td) / "rlvr.sock"
        state = _SyntheticRlvrState()

        class _UnixHTTPServer(socketserver.UnixStreamServer):
            allow_reuse_address = True

            def get_request(self):
                conn, _ = super().get_request()
                return conn, ("unix", 0)

        server = _UnixHTTPServer(str(sock_path), _make_handler(state))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = RolloutClient(f"unix://{sock_path}")
            res = client.rollout_group(
                [7, 8, 9], group_size=2, max_new_tokens=4, return_routing=False
            )
            assert res.policy_version == 0
            assert len(res.completions) == 2
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)
            if sock_path.exists():
                os.unlink(sock_path)


def test_mvp_rlvr_plan_rollout_server_flags(tmp_path: Path):
    plan = MVPRLVRPlan(
        rollout_server="unix:///tmp/gorgon-serve.sock",
        rollout_colocated_sleep=True,
        rollout_weight_dir=tmp_path / "weights_sync",
    )
    cmd = plan.build_rlvr_command()
    assert "--rollout-server" in cmd
    assert "unix:///tmp/gorgon-serve.sock" in cmd
    assert "--rollout-colocated-sleep" in cmd
    assert "--rollout-weight-dir" in cmd

    with pytest.raises(ValueError, match="rollout_colocated_sleep"):
        MVPRLVRPlan(rollout_server=None, rollout_colocated_sleep=True).validate()

    with pytest.raises(ValueError, match="unsupported rollout_server"):
        MVPRLVRPlan(rollout_server="invalid://host").validate()

    with pytest.raises(ValueError, match="async_verifier_queue"):
        MVPRLVRPlan(
            rollout_server="unix:///tmp/gorgon-serve.sock",
            rollout_colocated_sleep=True,
            async_verifier_queue=True,
        ).validate()


def test_convert_safetensors_dtype_bf16_fp16_halves_size_and_preserves_int_tensors(tmp_path: Path):
    from safetensors import safe_open
    from safetensors.numpy import save_file
    from src.train.rollout_client import convert_safetensors_dtype

    src = tmp_path / "src.safetensors"
    w_f32 = np.linspace(-2.5, 2.5, 4096, dtype=np.float32).reshape(64, 64)
    special = np.array([0.0, -0.0, 1.0, -1.5, float("inf"), float("-inf"), float("nan")], dtype=np.float32)
    q_u32 = np.arange(128, dtype=np.uint32).reshape(16, 8)
    save_file({"weight": w_f32, "special": special, "codes": q_u32}, str(src))
    orig_size = src.stat().st_size

    dst_bf16 = tmp_path / "dst_bf16.safetensors"
    convert_safetensors_dtype(src, dst_bf16, sync_dtype="bf16")
    assert dst_bf16.stat().st_size < orig_size * 0.65
    raw_bytes = dst_bf16.read_bytes()
    raw_hdr_len = int.from_bytes(raw_bytes[:8], "little")
    hdr = json.loads(raw_bytes[8 : 8 + raw_hdr_len].decode("utf-8"))
    payload = raw_bytes[8 + raw_hdr_len :]
    assert hdr["weight"]["dtype"] == "BF16"
    assert hdr["weight"]["shape"] == [64, 64]
    assert hdr["codes"]["dtype"] == "U32"
    # Decode BF16 bit patterns back to float32 to verify numerical accuracy & NaN/Inf handling.
    s0, s1 = hdr["special"]["data_offsets"]
    sp_u16 = np.frombuffer(payload[s0:s1], dtype="<u2")
    sp_f32 = (sp_u16.astype(np.uint32) << np.uint32(16)).view("<f4")
    assert sp_f32[0] == 0.0 and sp_f32[2] == 1.0 and sp_f32[3] == -1.5
    assert np.isposinf(sp_f32[4]) and np.isneginf(sp_f32[5]) and np.isnan(sp_f32[6])
    assert int(sp_u16[6]) == 0x7FC0

    dst_fp16 = tmp_path / "dst_fp16.safetensors"
    convert_safetensors_dtype(src, dst_fp16, sync_dtype="fp16")
    assert dst_fp16.stat().st_size < orig_size * 0.65
    with safe_open(str(dst_fp16), framework="numpy") as f:
        got_w = f.get_tensor("weight")
        got_c = f.get_tensor("codes")
        assert got_w.dtype == np.float16
        assert np.allclose(got_w.astype(np.float32), w_f32, atol=1e-2)
        assert np.array_equal(got_c, q_u32)

    with pytest.raises(ValueError, match="unsupported sync_dtype"):
        convert_safetensors_dtype(src, tmp_path / "bad.safetensors", sync_dtype="int4")


def test_export_and_sync_weights_records_timing_and_bf16_conversion(tmp_path: Path):
    from safetensors.numpy import save_file

    state = _SyntheticRlvrState()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = RolloutClient(f"http://127.0.0.1:{port}")
        sync_dir = tmp_path / "sync_bf16"

        def _save_real(path: str) -> None:
            save_file({"w": np.ones((32, 32), dtype=np.float32)}, path)
            Path(f"{path}.config.json").write_text("{}", encoding="utf-8")

        out = client.export_and_sync_weights(
            _save_real, sync_dir, policy_version=1, sync_dtype="bf16"
        )
        assert out.exists()
        raw_hdr_len = int.from_bytes(out.read_bytes()[:8], "little")
        hdr = json.loads(out.read_bytes()[8 : 8 + raw_hdr_len].decode("utf-8"))
        assert hdr["w"]["dtype"] == "BF16"
        assert client.last_sync_timing["weight_export_s"] >= 0.0
        assert client.last_sync_timing["weight_reload_s"] >= 0.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_rlvr_amortized_wave_and_step_timing_breakdown(tmp_path: Path):
    """End-to-end scripts/rlvr.py wave amortization: 4 steps with M=2 performs 2 sleep/wake cycles
    and records all 6 step_timing_breakdown keys in telemetry.json (#645)."""
    pytest.importorskip("torch")
    import subprocess
    import sys

    from src.model.blocks import load_config
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config("config/toy.yaml")
    init_model = CUDAMambaModel(cfg, device="cpu")
    init_ckpt = tmp_path / "init.safetensors"
    init_model.save(str(init_ckpt))

    problems = tmp_path / "problems.jsonl"
    problems.write_text(
        "\n".join(
            json.dumps({"id": f"p{i}", "prompt": f"2 + {i} = ", "answer": str(2 + i)})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "rlvr_out"
    sync_dir = tmp_path / "sync_dir"
    state = _SyntheticRlvrState()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/rlvr.py",
                "--config",
                "config/toy.yaml",
                "--backend",
                "cuda",
                "--init",
                str(init_ckpt),
                "--byte-fallback",
                "--problems",
                str(problems),
                "--reward",
                "exact",
                "--steps",
                "4",
                "--group-size",
                "2",
                "--max-new-tokens",
                "4",
                "--use-tis",
                "--rollout-server",
                f"http://127.0.0.1:{port}",
                "--rollout-colocated-sleep",
                "--rollout-weight-dir",
                str(sync_dir),
                "--rollout-prompts-per-sync",
                "2",
                "--reload-every",
                "3",
                "--rollout-sync-dtype",
                "bf16",
                "--out",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode == 0, f"rlvr.py failed:\n{proc.stdout}\n{proc.stderr}"
        # 4 steps with M=2 => 2 waves => 2 sleep and 2 wake calls; with reload-every=3,
        # wave 1 (policy_version=2 < 3) wakes without re-exporting, wave 2 (policy_version=4 >= 3) reloads.
        assert state.sleep_calls == 2, f"expected 2 sleep calls, got {state.sleep_calls}"
        assert state.wake_calls == 2, f"expected 2 wake calls, got {state.wake_calls}"
        assert state.policy_version == 4, f"expected final policy_version=4, got {state.policy_version}"
        telemetry = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
        breakdown = telemetry.get("step_timing_breakdown", {})
        for key in (
            "rollout_decode_s",
            "sleep_s",
            "verifier_wait_s",
            "policy_update_s",
            "weight_export_s",
            "weight_reload_s",
        ):
            assert key in breakdown, f"missing {key} in step_timing_breakdown"
            assert breakdown[key] >= 0.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_export_and_sync_weights_cleans_tmp_on_save_failure(tmp_path: Path):
    client = RolloutClient("http://127.0.0.1:1")
    sync_dir = tmp_path / "sync"

    def _failing_save(path: str) -> None:
        Path(path).write_bytes(b"partial")
        Path(f"{path}.config.json").write_text("{}", encoding="utf-8")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        client.export_and_sync_weights(_failing_save, sync_dir, policy_version=7)

    leftovers = list(sync_dir.iterdir())
    assert leftovers == []
