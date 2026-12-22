"""Unit tests for local AST/tsc fast syntax pre-filter and OverlayFS warm container pool (#576)."""

from __future__ import annotations

from pathlib import Path

from src.runtime.sandbox import (
    FastPrefilterGate,
    OverlayFSContainerPool,
    fast_syntax_prefilter,
)


def test_fast_syntax_prefilter_python_and_typescript() -> None:
    """AST/tsc fast pre-filter rejects syntax-broken rollouts locally before container dispatch (#576)."""
    gate = FastPrefilterGate()

    ok_py = gate.check("def add(a: int, b: int) -> int:\n    return a + b\n", language="python")
    assert ok_py.ok is True
    assert ok_py.error is None

    bad_py = gate.check("def broken(:\n    return 1\n", language="python")
    assert bad_py.ok is False
    assert bad_py.error is not None and "SyntaxError" in bad_py.error

    ok_ts = gate.check("export function greet(name: string): string { return `hi ${name}`; }\n", language="typescript")
    assert ok_ts.ok is True

    # Valid TS with apostrophes in line/block comments must not false-positive in fallback lexer
    ok_ts_comment = fast_syntax_prefilter(
        "// don't fail on contractions\n/* can't fail either */\nexport const v = (1 + 2);\n",
        language="typescript",
        tsc_bin="",
    )
    assert ok_ts_comment.ok is True, f"Unexpected TS comment false positive: {ok_ts_comment.error}"

    bad_ts = gate.check("export function broken(x: number { return x; ", language="typescript")
    assert bad_ts.ok is False
    assert bad_ts.error is not None

    empty = fast_syntax_prefilter("   ", language="python")
    assert empty.ok is False

    telem = gate.telemetry()
    assert telem["prefilter_checked"] == 4
    assert telem["prefilter_rejected"] == 2


def test_overlayfs_warm_container_pool_sub_10ms_reset_and_ro_tests(tmp_path: Path) -> None:
    """Warm pool discards rollout temp files on release in < 10 ms and preserves :ro /tests isolation (#576)."""
    base_ws = tmp_path / "base_workspace"
    base_ws.mkdir()
    (base_ws / "main.py").write_text("VALUE = 42\n", encoding="utf-8")

    tests_dir = tmp_path / "tests_ro"
    tests_dir.mkdir()
    (tests_dir / "test_main.py").write_text("assert True\n", encoding="utf-8")

    with OverlayFSContainerPool(base_ws, tests_dir=tests_dir, pool_size=2) as pool:
        slot = pool.acquire()
        # Base file is visible inside pooled workspace
        assert (slot.workspace_dir / "main.py").read_text(encoding="utf-8") == "VALUE = 42\n"
        # Rollout writes dirty temporary files
        dirty = slot.workspace_dir / "rollout_artifact.tmp"
        dirty.write_text("dirty state", encoding="utf-8")
        assert dirty.is_file()

        mount_args = pool.docker_mount_args(slot)
        assert f"{tests_dir.resolve()}:/tests:ro" in mount_args

        reset_ms = pool.release(slot)
        assert reset_ms < 10.0, f"Expected < 10 ms workspace reset, got {reset_ms:.2f} ms"

        # Next rollout sees a clean workspace with base files intact and dirty file gone
        slot2 = pool.acquire()
        assert (slot2.workspace_dir / "main.py").read_text(encoding="utf-8") == "VALUE = 42\n"
        assert not (slot2.workspace_dir / "rollout_artifact.tmp").exists()
        assert not (base_ws / "rollout_artifact.tmp").exists()
        pool.release(slot2)

        # Double-releasing an already released slot must fail fast
        import pytest
        with pytest.raises(ValueError, match="double release"):
            pool.release(slot2)

        telem = pool.telemetry()
        assert telem["resets"] == 2
        assert telem["mean_reset_ms"] < 10.0


def test_overlayfs_pool_isolates_base_file_edits_and_avoids_symlinks(tmp_path: Path) -> None:
    """Editing an existing base file in a slot must never mutate base_workspace or use symlinks."""
    base_ws = tmp_path / "base_workspace"
    base_ws.mkdir()
    (base_ws / "main.py").write_text("VALUE = 42\n", encoding="utf-8")

    with OverlayFSContainerPool(base_ws, pool_size=1) as pool:
        slot = pool.acquire()
        slot_main = slot.workspace_dir / "main.py"
        assert not slot_main.is_symlink(), "Slot file must be an isolated copy, not a symlink to base_workspace"
        slot_main.write_text("VALUE = 9999\n", encoding="utf-8")
        assert (base_ws / "main.py").read_text(encoding="utf-8") == "VALUE = 42\n"

        pool.release(slot)
        slot2 = pool.acquire()
        assert (slot2.workspace_dir / "main.py").read_text(encoding="utf-8") == "VALUE = 42\n"
        pool.release(slot2)


def test_overlayfs_pool_thread_safety(tmp_path: Path) -> None:
    """Concurrent acquire/release/telemetry calls across threads must not collide or raise."""
    import concurrent.futures

    base_ws = tmp_path / "base_workspace"
    base_ws.mkdir()
    (base_ws / "main.py").write_text("VALUE = 1\n", encoding="utf-8")

    with OverlayFSContainerPool(base_ws, pool_size=4) as pool:
        def _worker(idx: int) -> int:
            slot = pool.acquire()
            try:
                (slot.workspace_dir / "main.py").write_text(f"VALUE = {idx}\n", encoding="utf-8")
                _ = pool.telemetry()
                return slot.slot_id
            finally:
                pool.release(slot)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_worker, i) for i in range(4)]
            slot_ids = [f.result() for f in futs]
        assert len(slot_ids) == 4
        assert (base_ws / "main.py").read_text(encoding="utf-8") == "VALUE = 1\n"
        assert pool.telemetry()["resets"] == 4


def test_overlayfs_pool_unmount_failure_does_not_rmtree_active_mount(tmp_path: Path, monkeypatch) -> None:
    """Failed umount + umount -l must raise RuntimeError and skip shutil.rmtree on an active mount."""
    import shutil
    import subprocess
    import pytest

    base_ws = tmp_path / "base_workspace"
    base_ws.mkdir()
    (base_ws / "main.py").write_text("VALUE = 1\n", encoding="utf-8")

    pool = OverlayFSContainerPool(base_ws, pool_size=1)
    slot = pool.acquire()
    slot.overlay_mounted = True

    rmtree_called = {"n": 0}
    real_rmtree = shutil.rmtree

    def _spy_rmtree(path, *args, **kwargs):
        rmtree_called["n"] += 1
        return real_rmtree(path, *args, **kwargs)

    def _fail_umount(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="target is busy")

    monkeypatch.setattr("src.runtime.sandbox.subprocess.run", _fail_umount)
    monkeypatch.setattr("src.runtime.sandbox.shutil.rmtree", _spy_rmtree)

    with pytest.raises(RuntimeError, match="Failed to unmount overlay slot"):
        pool._teardown_slot_layers(slot)

    assert slot.overlay_mounted is True
    assert rmtree_called["n"] == 0

    # Clean up without raising
    slot.overlay_mounted = False
    monkeypatch.undo()
    pool.close()


def test_fast_syntax_prefilter_typescript_allows_relative_imports_but_rejects_ts1xxx(monkeypatch) -> None:
    """Isolated tsc --noEmit ignores TS2307 unresolved relative imports while rejecting TS1xxx syntax errors."""
    import subprocess

    ts_with_import = 'import { foo } from "./bar";\nexport const x: number = foo(1);\n'

    def _mock_tsc_ts2307(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            returncode=2,
            stdout="rollout.ts(1,21): error TS2307: Cannot find module './bar' or its corresponding type declarations.\n",
            stderr="",
        )

    monkeypatch.setattr("src.runtime.sandbox.subprocess.run", _mock_tsc_ts2307)
    ok_res = fast_syntax_prefilter(ts_with_import, language="typescript", tsc_bin="/fake/tsc")
    assert ok_res.ok is True, f"Valid TS with relative import was false-rejected: {ok_res.error}"

    def _mock_tsc_ts1005(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            returncode=2,
            stdout="rollout.ts(1,15): error TS1005: ';' expected.\n",
            stderr="",
        )

    monkeypatch.setattr("src.runtime.sandbox.subprocess.run", _mock_tsc_ts1005)
    bad_res = fast_syntax_prefilter("export const x = ;", language="typescript", tsc_bin="/fake/tsc")
    assert bad_res.ok is False
    assert bad_res.error is not None and "TS1005" in bad_res.error
