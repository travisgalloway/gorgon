"""Training loggers: JSONL plus local-first Trackio SQLite/Parquet tracking (#534).

Backend-free (ABOVE THE SEAM — no `mlx`, `torch`, or `bitsandbytes` imports).
Plugs into `train.loop.train(logger=...)`; the loop hands it a payload dict per
logged step (step, lr, loss, grad_norm, val_loss, ...).

- `JsonlLogger`: writes line-delimited JSON to `<out>/metrics.jsonl` and echoes
  selected keys to stdout. Opens in truncate mode by default (fresh run); pass
  `append=True` to preserve prior logs across a resume.
- `TrackioLogger`: rank-0-only local-first tracker backed by stdlib `sqlite3`
  (WAL mode) with lazy forwarding to Hugging Face `trackio` when installed.
  Provides preemption-safe `snapshot_metrics(dst_dir)` using SQLite's online
  backup API (`sqlite3.Connection.backup()`) + atomic temp-file swap and
  optional `pyarrow` Parquet export prior to R2 checkpoint sync.
- `CompositeLogger` / `create_logger`: composes `JsonlLogger` + `TrackioLogger`
  so `scripts/mvp_pretrain.py monitor` / `verify-completion` continue reading
  `metrics.jsonl` unchanged.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

_ECHO_KEYS = (
    "event",
    "step",
    "seq_len",
    "lr",
    "loss",
    "train_bpb",
    "grad_norm",
    "tokens_per_sec",
    "val_loss",
    "val_bpb",
    "val_perplexity",
    "moe_max_vio",
    "moe_util_var",
    "moe_first_layer_max_vio",
    "moe_first_layer_min_vio",
    "moe_first_layer_load_span",
    "moe_router_entropy",
    "moe_domain_overlap",
    "moe_domain_overlap_noncode",
    "moe_domain_overlap_code_vs_prose",
    "moe_kill_triggered",
)

_SCALAR_COLUMNS = (
    "loss",
    "lr",
    "grad_norm",
    "val_loss",
    "val_bpb",
    "val_perplexity",
    "tokens_per_sec",
)


def _normalize_value(value: Any) -> Any:
    """Convert scalar-like objects (e.g. numpy scalars) to strict JSON-safe Python primitives.

    Non-finite floats (`nan`, `inf`, `-inf`) are normalized to `None` so JSONL, SQLite,
    Parquet, and optional `trackio` sinks always receive valid RFC 8259 JSON values.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item") and callable(value.item):
        try:
            return _normalize_value(value.item())
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _as_optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return None


def _as_optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _fsync_file(path: Path) -> None:
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.parent / f".tmp-{path.name}-{uuid.uuid4().hex}"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _remove_sqlite_with_sidecars(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)


def restore_trackio_db_from_snapshot(
    snapshot_dir: Path | str,
    target_db_path: Path | str,
) -> bool:
    """Atomically seed a missing local Trackio SQLite DB from a restored R2 snapshot.

    Returns True if `target_db_path` was seeded from `<snapshot_dir>/metrics_snapshot.sqlite`,
    or False if `target_db_path` already exists or no snapshot file is present.
    """
    target = Path(target_db_path)
    snap_db = Path(snapshot_dir) / "metrics_snapshot.sqlite"
    if target.exists() or not snap_db.is_file():
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target.parent / f".tmp-{target.name}-{uuid.uuid4().hex}"
    try:
        with (
            contextlib.closing(sqlite3.connect(f"file:{snap_db}?mode=ro", uri=True)) as src_conn,
            contextlib.closing(sqlite3.connect(str(tmp_db))) as dst_conn,
        ):
            src_conn.backup(dst_conn)
            dst_conn.execute("PRAGMA journal_mode=DELETE;")
            dst_conn.commit()
        for suffix in ("-wal", "-shm"):
            Path(f"{tmp_db}{suffix}").unlink(missing_ok=True)
        _fsync_file(tmp_db)
        os.replace(tmp_db, target)
        for suffix in ("-wal", "-shm"):
            Path(f"{target}{suffix}").unlink(missing_ok=True)
    except BaseException:
        _remove_sqlite_with_sidecars(tmp_db)
        raise
    return True


class JsonlLogger:
    def __init__(self, path: str | Path, echo: bool = True, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self._f = self.path.open("a" if append else "w", encoding="utf-8")

    def __call__(self, payload: dict) -> None:
        if self._f.closed:
            return
        self._f.write(json.dumps(_normalize_value(payload), allow_nan=False) + "\n")
        self._f.flush()
        if self.echo:
            # `event`/`seq_len` make a #216 length-curriculum stage change visible in the
            # terminal — otherwise a boundary (and the CUDA recompile that follows it)
            # looks like an unexplained stall.
            # #217 — the routing signal has to be visible live, not only in
            # metrics.jsonl; `moe_kill_triggered` is a bool and formats through the
            # non-float branch below.
            parts = [
                f"{k}={payload[k]:.4g}" if isinstance(payload.get(k), float)
                else f"{k}={payload[k]}"
                for k in _ECHO_KEYS
                if k in payload
            ]
            print("  ".join(parts))

    def log(self, payload: dict) -> None:
        """Alias for `__call__(payload)`."""
        self(payload)

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> "JsonlLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class TrackioLogger:
    """Rank-0 local-first SQLite WAL + lazy Hugging Face Trackio metrics logger (#534).

    Non-zero ranks (`rank != 0`) are strict no-ops: they never create or open a SQLite
    database, never import `trackio`, and treat log/snapshot calls as silent no-ops.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        project: str = "gorgon",
        run_name: str | None = None,
        rank: int = 0,
        append: bool = False,
        config: dict | None = None,
        enable_trackio: bool = True,
        require_trackio: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.project = str(project)
        self.run_name = run_name or self.db_path.parent.name or "default"
        self.rank = int(rank)
        self.append = bool(append)
        self.enable_trackio = bool(enable_trackio)
        self.require_trackio = bool(require_trackio)
        self.trackio_active = False
        self._trackio: Any = None
        self._conn: sqlite3.Connection | None = None
        self._closed = False

        if self.rank != 0:
            return

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.append:
            _remove_sqlite_with_sidecars(self.db_path)

        self._conn = sqlite3.connect(str(self.db_path))
        try:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step INTEGER,
                    timestamp REAL NOT NULL,
                    event TEXT,
                    loss REAL,
                    lr REAL,
                    grad_norm REAL,
                    val_loss REAL,
                    val_bpb REAL,
                    val_perplexity REAL,
                    tokens_per_sec REAL,
                    metrics_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_metrics_step ON metrics(step);")
            self._conn.commit()

            if self.enable_trackio:
                self._init_trackio(config=config)
        except BaseException:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None
            raise

    def _init_trackio(self, *, config: dict | None) -> None:
        try:
            trackio_mod = importlib.import_module("trackio")
        except ImportError as exc:
            if self.require_trackio:
                raise RuntimeError(
                    "trackio is required but not installed. "
                    "Install with: pip install -e '.[logging]'"
                ) from exc
            return

        init_fn = getattr(trackio_mod, "init", None)
        if not callable(init_fn):
            if self.require_trackio:
                raise RuntimeError("Installed 'trackio' module does not expose init()")
            return

        init_kwargs: dict[str, Any] = {
            "project": self.project,
            "name": self.run_name,
            "config": _normalize_value(config or {}),
        }
        if self.append:
            init_kwargs["resume"] = "allow"
        try:
            init_fn(**init_kwargs)
        except TypeError:
            # Older/minimal trackio stubs may not accept `resume` or `config`.
            init_kwargs.pop("resume", None)
            try:
                init_fn(**init_kwargs)
            except TypeError:
                init_fn(project=self.project, name=self.run_name)

        self._trackio = trackio_mod
        self.trackio_active = True

    def __call__(self, payload: dict) -> None:
        if self.rank != 0 or self._closed or self._conn is None:
            return

        normalized = _normalize_value(payload)
        if not isinstance(normalized, dict):
            raise TypeError(f"logger payload must be a dict, got {type(payload).__name__}")

        raw_step = normalized.get("step")
        step = _as_optional_int(raw_step)
        raw_event = normalized.get("event")
        event = str(raw_event) if raw_event is not None else None
        ts = time.time()

        scalars = [_as_optional_float(normalized.get(col)) for col in _SCALAR_COLUMNS]
        self._conn.execute(
            """
            INSERT INTO metrics (
                run_id, step, timestamp, event,
                loss, lr, grad_norm, val_loss, val_bpb, val_perplexity, tokens_per_sec,
                metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_name,
                step,
                ts,
                event,
                *scalars,
                json.dumps(normalized, sort_keys=True, allow_nan=False),
            ),
        )
        self._conn.commit()

        if self._trackio is not None:
            log_fn = getattr(self._trackio, "log", None)
            if callable(log_fn):
                trackio_payload = {
                    k: v
                    for k, v in normalized.items()
                    if isinstance(v, (bool, int, float, str)) and k != "step"
                }
                if step is not None:
                    try:
                        log_fn(trackio_payload, step=step)
                    except TypeError:
                        trackio_payload["step"] = step
                        log_fn(trackio_payload)
                else:
                    log_fn(trackio_payload)

    def log(self, payload: dict) -> None:
        """Alias for `__call__(payload)`."""
        self(payload)

    def snapshot_metrics(
        self,
        dst_dir: Path | str,
        *,
        export_parquet: bool = True,
    ) -> dict[str, Any]:
        """Freeze a preemption-safe SQLite online backup + optional Parquet snapshot.

        Never copies the live WAL-mode database file directly: uses
        `sqlite3.Connection.backup()` into a temporary file, flushes with
        `PRAGMA journal_mode=DELETE`, fsyncs, and atomically `os.replace`s to
        `<dst_dir>/metrics_snapshot.sqlite`.
        """
        if self.rank != 0:
            return {"rank": self.rank, "skipped": True}
        if self._closed or self._conn is None:
            raise RuntimeError("TrackioLogger is closed")

        dst = Path(dst_dir)
        dst.mkdir(parents=True, exist_ok=True)

        self._conn.commit()
        final_db = dst / "metrics_snapshot.sqlite"
        tmp_db = dst / f".tmp-metrics-{uuid.uuid4().hex}.sqlite"

        dst_conn: sqlite3.Connection | None = None
        try:
            dst_conn = sqlite3.connect(str(tmp_db))
            self._conn.backup(dst_conn)
            dst_conn.execute("PRAGMA journal_mode=DELETE;")
            dst_conn.commit()
            dst_conn.close()
            dst_conn = None
            for suffix in ("-wal", "-shm"):
                Path(f"{tmp_db}{suffix}").unlink(missing_ok=True)
            _fsync_file(tmp_db)
            os.replace(tmp_db, final_db)
            for suffix in ("-wal", "-shm"):
                Path(f"{final_db}{suffix}").unlink(missing_ok=True)
        except BaseException:
            if dst_conn is not None:
                try:
                    dst_conn.close()
                except Exception:
                    pass
            _remove_sqlite_with_sidecars(tmp_db)
            raise

        # Read rows back from the frozen snapshot DB so Parquet/manifest reflect exact backup contents.
        with contextlib.closing(sqlite3.connect(f"file:{final_db}?mode=ro", uri=True)) as ro_conn:
            rows = ro_conn.execute(
                "SELECT id, run_id, step, timestamp, event, metrics_json FROM metrics ORDER BY id ASC"
            ).fetchall()

        row_count = len(rows)
        steps = [r[2] for r in rows if r[2] is not None]
        latest_step = max(steps) if steps else None

        parquet_exported = False
        parquet_file: str | None = None
        parquet_reason: str | None = None
        fallback_jsonl: str | None = None

        if export_parquet:
            try:
                pa = importlib.import_module("pyarrow")
                pq = importlib.import_module("pyarrow.parquet")
            except ImportError:
                parquet_exported = False
                parquet_reason = "pyarrow_unavailable"
                fallback_path = dst / "metrics_snapshot.jsonl"
                jsonl_lines = []
                for row_id, run_id, step, ts, event, metrics_json in rows:
                    rec = json.loads(metrics_json)
                    rec.setdefault("id", row_id)
                    rec.setdefault("run_id", run_id)
                    if step is not None:
                        rec.setdefault("step", step)
                    rec.setdefault("timestamp", ts)
                    if event is not None:
                        rec.setdefault("event", event)
                    jsonl_lines.append(json.dumps(rec, sort_keys=True, allow_nan=False))
                _atomic_write_text(
                    fallback_path,
                    ("\n".join(jsonl_lines) + "\n") if jsonl_lines else "",
                )
                (dst / "metrics_snapshot.parquet").unlink(missing_ok=True)
                fallback_jsonl = fallback_path.name
            else:
                table = self._rows_to_pyarrow_table(pa, rows)
                final_pq = dst / "metrics_snapshot.parquet"
                tmp_pq = dst / f".tmp-metrics-{uuid.uuid4().hex}.parquet"
                try:
                    pq.write_table(table, str(tmp_pq))
                    _fsync_file(tmp_pq)
                    os.replace(tmp_pq, final_pq)
                except BaseException:
                    tmp_pq.unlink(missing_ok=True)
                    raise
                (dst / "metrics_snapshot.jsonl").unlink(missing_ok=True)
                parquet_exported = True
                parquet_file = final_pq.name
        else:
            parquet_reason = "disabled"
            (dst / "metrics_snapshot.parquet").unlink(missing_ok=True)
            (dst / "metrics_snapshot.jsonl").unlink(missing_ok=True)

        meta: dict[str, Any] = {
            "rank": self.rank,
            "skipped": False,
            "run_id": self.run_name,
            "project": self.project,
            "row_count": row_count,
            "latest_step": latest_step,
            "sqlite_file": final_db.name,
            "parquet_exported": parquet_exported,
            "parquet_file": parquet_file,
            "parquet_reason": parquet_reason,
            "fallback_jsonl": fallback_jsonl,
            "trackio_active": self.trackio_active,
        }
        _atomic_write_text(
            dst / "metrics_snapshot_meta.json",
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
        )
        return meta

    @staticmethod
    def _rows_to_pyarrow_table(pa: Any, rows: list[tuple[Any, ...]]) -> Any:
        parsed_payloads = [json.loads(r[5]) for r in rows]
        base_cols = {"id", "run_id", "step", "timestamp", "event", "metrics_json"}
        extra_keys: list[str] = sorted(
            {
                k
                for payload in parsed_payloads
                if isinstance(payload, dict)
                for k, v in payload.items()
                if k not in base_cols and isinstance(v, (bool, int, float, str))
            }
        )

        columns: dict[str, Any] = {
            "id": pa.array([r[0] for r in rows], type=pa.int64()),
            "run_id": pa.array([r[1] for r in rows], type=pa.string()),
            "step": pa.array([r[2] for r in rows], type=pa.int64()),
            "timestamp": pa.array([r[3] for r in rows], type=pa.float64()),
            "event": pa.array([r[4] for r in rows], type=pa.string()),
            "metrics_json": pa.array([r[5] for r in rows], type=pa.string()),
        }

        for key in extra_keys:
            raw_vals = [
                payload.get(key) if isinstance(payload, dict) else None
                for payload in parsed_payloads
            ]
            non_null = [v for v in raw_vals if v is not None]
            if not non_null:
                columns[key] = pa.array(raw_vals, type=pa.string())
            elif all(isinstance(v, bool) for v in non_null):
                columns[key] = pa.array(raw_vals, type=pa.bool_())
            elif all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
                columns[key] = pa.array(raw_vals, type=pa.int64())
            elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
                columns[key] = pa.array(
                    [float(v) if v is not None else None for v in raw_vals],
                    type=pa.float64(),
                )
            elif all(isinstance(v, str) for v in non_null):
                columns[key] = pa.array(raw_vals, type=pa.string())
            else:
                columns[key] = pa.array(
                    [str(v) if v is not None else None for v in raw_vals],
                    type=pa.string(),
                )

        return pa.table(columns)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._trackio is not None:
            finish_fn = getattr(self._trackio, "finish", None)
            if callable(finish_fn):
                try:
                    finish_fn()
                except Exception:
                    pass
            self._trackio = None
            self.trackio_active = False
        if self._conn is not None:
            try:
                self._conn.commit()
            finally:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "TrackioLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class CompositeLogger:
    """Fan-out logger composing `JsonlLogger` + `TrackioLogger` (or other sinks)."""

    def __init__(self, loggers: Sequence[Any]) -> None:
        self.loggers = list(loggers)

    def __call__(self, payload: dict) -> None:
        for logger in self.loggers:
            logger(payload)

    def log(self, payload: dict) -> None:
        """Alias for `__call__(payload)`."""
        self(payload)

    def snapshot_metrics(
        self,
        dst_dir: Path | str,
        *,
        export_parquet: bool = True,
    ) -> dict[str, Any] | None:
        result: dict[str, Any] | None = None
        for logger in self.loggers:
            snap_fn = getattr(logger, "snapshot_metrics", None)
            if callable(snap_fn):
                result = snap_fn(dst_dir, export_parquet=export_parquet)
        return result

    def close(self) -> None:
        first_exc: BaseException | None = None
        for logger in self.loggers:
            close_fn = getattr(logger, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> "CompositeLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _NoopLogger:
    """Silent logger for non-zero distributed ranks."""

    def __init__(self, rank: int = 1) -> None:
        self.rank = int(rank)

    def __call__(self, payload: dict) -> None:
        return

    def log(self, payload: dict) -> None:
        return

    def snapshot_metrics(
        self,
        dst_dir: Path | str,
        *,
        export_parquet: bool = True,
    ) -> dict[str, Any]:
        return {"rank": self.rank, "skipped": True}

    def close(self) -> None:
        return

    def __enter__(self) -> "_NoopLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def create_logger(
    out_dir: str | Path,
    *,
    backend: str = "jsonl",
    rank: int = 0,
    echo: bool = True,
    append: bool = False,
    project: str = "gorgon",
    run_name: str | None = None,
    db_path: str | Path | None = None,
    config: dict | None = None,
    enable_trackio: bool = True,
    require_trackio: bool = False,
) -> JsonlLogger | CompositeLogger | _NoopLogger:
    """Factory for rank-aware training loggers (`jsonl` or `trackio` + `jsonl`)."""
    if backend not in ("jsonl", "trackio"):
        raise ValueError(f"Unsupported tracker backend {backend!r}; expected 'jsonl' or 'trackio'")

    if rank != 0:
        return _NoopLogger(rank=rank)

    out = Path(out_dir)
    jsonl = JsonlLogger(out / "metrics.jsonl", echo=echo, append=append)
    if backend == "jsonl":
        return jsonl

    resolved_db = Path(db_path) if db_path is not None else (out / "trackio_metrics.sqlite")
    resolved_run = run_name or out.name or "default"
    trackio_logger = TrackioLogger(
        resolved_db,
        project=project,
        run_name=resolved_run,
        rank=rank,
        append=append,
        config=config,
        enable_trackio=enable_trackio,
        require_trackio=require_trackio,
    )
    return CompositeLogger([jsonl, trackio_logger])
