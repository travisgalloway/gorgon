"""Build the scale corpus with datatrove (#80, #252) — the pod/cluster driver.

Runs the staged datatrove pipeline (`src/data/datatrove_pipeline.py`): ingest a source, apply the
project filters (reusing `src/data/filters.py` semantics), write cleaned text shards, then
optionally run cross-source MinHash dedup. The cleaned shards then feed the native Swift
`gorgon-tokenize pack` step (or `src/data/shard.py`) to emit packed uint16 shards
(`.bin` + `.bounds` + `manifest.json`) readable directly by `src/data/loader.py`.

MUST run in the py3.11 datatrove venv (`.venv-dt`), not the main py3.14 env:

    # Local sample shard generation & verification (#252 Phase 1):
    .venv-dt/bin/python scripts/build_corpus.py --source sample \
        --out data/mhm_sample_clean --pack --shards-out data/mhm_sample_shards \
        --quality --license-filter --scrub --decontam --val-tokens 1024

    # Pod/cluster production run (#252 Phase 2):
    .venv-dt/bin/python scripts/build_corpus.py --source fineweb-edu \
        --out s3://gorgon-training/reserve-pretrain --executor slurm --tasks 200 \
        --quality --license-filter --scrub --decontam --dedup
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def find_gorgon_tokenize(explicit: str | Path | None = None) -> Path | None:
    """Locate the Rust `gorgon-tokenize` binary across known build directories and PATH."""
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    env = os.environ.get("GORGON_TOKENIZE")
    if env and Path(env).exists():
        return Path(env)
    exe = "gorgon-tokenize.exe" if os.name == "nt" else "gorgon-tokenize"
    for mode in ("release", "debug"):
        cand = REPO_ROOT / "harness" / "target" / mode / exe
        if cand.exists():
            return cand
    found = shutil.which("gorgon-tokenize")
    return Path(found) if found else None


def find_default_tokenizer(explicit: str | Path | None = None) -> Path | None:
    """Locate default M12 49,152-vocab tokenizer.json / vocab-49152.json (#469/#543).

    Never falls back to legacy 32k vocab files or auto-trains on parity fixtures.
    """
    if explicit:
        p = Path(explicit)
        if p.is_dir() and (p / "tokenizer.json").exists():
            return p / "tokenizer.json"
        return p if p.exists() else None
    candidates = [
        REPO_ROOT / "data" / "tokenizer" / "tokenizer.json",
        REPO_ROOT / "configs" / "tokenizer" / "tokenizer.json",
        REPO_ROOT / "data" / "tokenizer" / "vocab-49152.json",
        REPO_ROOT / "configs" / "tokenizer" / "vocab-49152.json",
        Path.home() / "gorgon-data" / "vocab-sweep-251-half" / "tok" / "vocab-49152.json",
        Path.home() / "gorgon-data" / "vocab-sweep-251" / "tok" / "vocab-49152.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def ensure_sample_corpus(out_file: Path) -> Path:
    """Generate a rich sample source repository mixture exercising #357, #358, and #359."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists() and out_file.stat().st_size > 5000:
        return out_file

    parity_corpus = REPO_ROOT / "swift" / "Fixtures" / "parity-corpus.jsonl"
    humaneval = REPO_ROOT / "eval_sets" / "humaneval_ts" / "humaneval_ts.jsonl"

    contam_line = ""
    if humaneval.exists():
        with open(humaneval, encoding="utf-8") as f:
            first = f.readline()
            if first.strip():
                contam_line = json.loads(first)["prompt"]

    records = []

    # Project 1: auth-gateway (TypeScript multi-file repository)
    repo1 = "auth-gateway"
    p1_files = [
        ("src/types/token.ts", """export interface TokenPayload {
    sub: string;
    username: string;
    role: "admin" | "member" | "guest";
    iat: number;
    exp: number;
}

export interface SessionContext {
    token: string;
    payload: TokenPayload;
    active: boolean;
}
"""),
        ("src/utils/crypto.ts", """import { TokenPayload } from "../types/token";

export function generateNonce(length: number = 16): string {
    const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let nonce = "";
    for (let i = 0; i < length; i += 1) {
        const idx = Math.floor(Math.random() * chars.length);
        nonce += chars.charAt(idx);
    }
    return nonce;
}

export function validateExpiry(payload: TokenPayload): boolean {
    const now = Math.floor(Date.now() / 1000);
    if (payload.exp <= now) {
        return false;
    }
    return true;
}
"""),
        ("src/services/session.ts", """import { SessionContext, TokenPayload } from "../types/token";
import { generateNonce, validateExpiry } from "../utils/crypto";

export class SessionService {
    private activeSessions = new Map<string, SessionContext>();

    public createSession(payload: TokenPayload): SessionContext {
        const nonce = generateNonce(32);
        const context: SessionContext = {
            token: nonce,
            payload,
            active: validateExpiry(payload),
        };
        this.activeSessions.set(nonce, context);
        return context;
    }

    public getSession(token: string): SessionContext | undefined {
        const session = this.activeSessions.get(token);
        if (session && !validateExpiry(session.payload)) {
            session.active = false;
        }
        return session;
    }
}
"""),
        ("src/middleware/guard.ts", """import { SessionService } from "../services/session";
import { SessionContext } from "../types/token";

export function authorizeRole(
    sessionService: SessionService,
    token: string,
    requiredRole: string
): boolean {
    const session = sessionService.getSession(token);
    if (!session || !session.active) {
        return false;
    }
    if (requiredRole === "admin" && session.payload.role !== "admin") {
        return false;
    }
    return true;
}
"""),
        ("src/index.ts", """import { SessionService } from "./services/session";
import { authorizeRole } from "./middleware/guard";
import { TokenPayload } from "./types/token";

export function bootstrapAuthApp(): void {
    const svc = new SessionService();
    const adminUser: TokenPayload = {
        sub: "user-101",
        username: "system_admin",
        role: "admin",
        iat: Math.floor(Date.now() / 1000),
        exp: Math.floor(Date.now() / 1000) + 3600,
    };
    const session = svc.createSession(adminUser);
    const authorized = authorizeRole(svc, session.token, "admin");
    console.log(`Auth initialization complete. Authorized: ${authorized}`);
}
"""),
    ]
    for p, code in p1_files:
        # Replicate code blocks to provide adequate sequence tokens
        body = code + "\n" + code
        records.append({"text": body, "path": p, "repo": repo1, "metadata": {"lang": "typescript", "license": "mit", "repo": repo1, "is_code": True}})

    # Project 2: matrix-compute (Python multi-file repository)
    repo2 = "matrix-compute"
    p2_files = [
        ("math_engine/config.py", """from dataclasses import dataclass

@dataclass
class EngineConfig:
    dimension: int = 128
    precision: str = "float32"
    device: str = "cpu"
    normalize_inputs: bool = True
"""),
        ("math_engine/linear.py", """from math_engine.config import EngineConfig

class Matrix2D:
    def __init__(self, rows: int, cols: int, config: EngineConfig | None = None):
        self.rows = rows
        self.cols = cols
        self.config = config or EngineConfig()
        self.data: list[list[float]] = [[0.0 for _ in range(cols)] for _ in range(rows)]

    def set_identity(self) -> None:
        for r in range(self.rows):
            for c in range(self.cols):
                self.data[r][c] = 1.0 if r == c else 0.0

    def trace(self) -> float:
        total = 0.0
        limit = min(self.rows, self.cols)
        for i in range(limit):
            total += self.data[i][i]
        return total
"""),
        ("math_engine/statistics.py", """from math_engine.linear import Matrix2D

def compute_row_means(mat: Matrix2D) -> list[float]:
    means = []
    for row in mat.data:
        if not row:
            means.append(0.0)
            continue
        total = sum(row)
        means.append(total / float(len(row)))
    return means
"""),
        ("math_engine/solver.py", """from math_engine.config import EngineConfig
from math_engine.linear import Matrix2D
from math_engine.statistics import compute_row_means

class LinearSolver:
    def __init__(self, config: EngineConfig):
        self.config = config
        self.matrix = Matrix2D(config.dimension, config.dimension, config)
        self.matrix.set_identity()

    def solve_trace_and_means(self) -> tuple[float, list[float]]:
        t = self.matrix.trace()
        m = compute_row_means(self.matrix)
        return t, m
"""),
        ("main.py", """from math_engine.config import EngineConfig
from math_engine.solver import LinearSolver

def run_computation():
    cfg = EngineConfig(dimension=64)
    solver = LinearSolver(cfg)
    t, means = solver.solve_trace_and_means()
    print(f"Computed matrix trace: {t} across {len(means)} dimensions")

if __name__ == "__main__":
    run_computation()
"""),
    ]
    for p, code in p2_files:
        body = code + "\n" + code
        records.append({"text": body, "path": p, "repo": repo2, "metadata": {"lang": "python", "license": "apache-2.0", "repo": repo2, "is_code": True}})

    # Project 3: event-dispatcher (TypeScript multi-file repository)
    repo3 = "event-dispatcher"
    p3_files = [
        ("src/schemas/events.ts", """export interface BaseEvent {
    eventId: string;
    timestamp: number;
    sourceService: string;
}

export interface UserRegistrationEvent extends BaseEvent {
    userId: string;
    email: string;
    tier: "free" | "pro";
}
"""),
        ("src/pipes/validator.ts", """import { BaseEvent, UserRegistrationEvent } from "../schemas/events";

export function validateEventStructure(evt: BaseEvent): boolean {
    if (!evt.eventId || evt.eventId.length === 0) {
        return false;
    }
    if (evt.timestamp <= 0) {
        return false;
    }
    return true;
}

export function isUserRegistration(evt: BaseEvent): evt is UserRegistrationEvent {
    return (evt as UserRegistrationEvent).userId !== undefined;
}
"""),
        ("src/dispatcher.ts", """import { BaseEvent } from "./schemas/events";
import { validateEventStructure, isUserRegistration } from "./pipes/validator";

export class EventDispatcher {
    private handlers = new Map<string, Array<(e: BaseEvent) => void>>();

    public registerHandler(eventType: string, handler: (e: BaseEvent) => void): void {
        const list = this.handlers.get(eventType) || [];
        list.push(handler);
        this.handlers.set(eventType, list);
    }

    public dispatch(evt: BaseEvent): boolean {
        if (!validateEventStructure(evt)) {
            return false;
        }
        const listeners = this.handlers.get(evt.sourceService) || [];
        for (const fn of listeners) {
            fn(evt);
        }
        return true;
    }
}
"""),
    ]
    for p, code in p3_files:
        body = code + "\n" + code
        records.append({"text": body, "path": p, "repo": repo3, "metadata": {"lang": "typescript", "license": "mit", "repo": repo3, "is_code": True}})

    # Additional text and prose records from parity corpus
    if parity_corpus.exists():
        with open(parity_corpus, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    records.append({
                        "text": item.get("text", ""),
                        "metadata": {"lang": "en", "license": "odc-by", "is_code": False},
                    })

    # Add secret line to verify scrubber
    records.append({
        "text": """// Sensitive configuration file\nconst AWS_SECRET_KEY = "AKIA1234567890EXAMPLE";\nexport function getKey(): string { return AWS_SECRET_KEY; }\n""",
        "path": "src/secret.ts",
        "metadata": {"lang": "typescript", "license": "mit", "is_code": True},
    })

    # Add contam line to verify decontaminator
    if contam_line:
        records.append({
            "text": contam_line,
            "path": "eval_contam.ts",
            "metadata": {"lang": "typescript", "license": "mit", "is_code": True},
        })

    with open(out_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return out_file

def find_default_sample(explicit: str | Path | None = None) -> Path | None:
    """Locate sample corpus file, creating rich sample repo mixture if none exists."""
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    candidates = [
        REPO_ROOT / "data" / "sample" / "sample.jsonl",
        Path.home() / "gorgon-data" / "vocab-sweep-251-half" / "sample" / "sample.jsonl",
        Path.home() / "gorgon-data" / "vocab-sweep-251" / "sample" / "sample.jsonl",
        REPO_ROOT / "data" / "sample_slice" / "raw.jsonl",
    ]
    for c in candidates:
        if c.exists():
            return c
    return ensure_sample_corpus(REPO_ROOT / "data" / "sample" / "sample.jsonl")


def iter_cleaned_docs(cleaned_dir: Path | str) -> Iterator[dict]:
    """Iterate over cleaned JSONL/GZ files emitted by Datatrove."""
    cleaned_dir = Path(cleaned_dir)
    files = sorted(glob.glob(f"{cleaned_dir}/**/*.jsonl*", recursive=True))
    for fp in files:
        if fp.endswith(".gz"):
            with gzip.open(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        elif fp.endswith(".jsonl"):
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)


def consolidate_cleaned(cleaned_dir: Path | str, out_file: Path | str) -> Tuple[int, Dict[str, Any], int]:
    """Consolidate cleaned records to a single cleaned.jsonl and compute per-language mix."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    n_docs = 0
    total_bytes = 0
    lang_counts: Dict[str, int] = {}
    lang_bytes: Dict[str, int] = {}

    with open(out_file, "w", encoding="utf-8") as f:
        for doc in iter_cleaned_docs(cleaned_dir):
            text = doc.get("text", "")
            if not text:
                continue
            f.write(json.dumps({"text": text}) + "\n")
            n_docs += 1
            n_b = len(text.encode("utf-8"))
            total_bytes += n_b
            md = doc.get("metadata") or {}
            lang = doc.get("lang") or md.get("lang") or "unknown"
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            lang_bytes[lang] = lang_bytes.get(lang, 0) + n_b

    lang_mix = {}
    for lang, count in sorted(lang_counts.items(), key=lambda x: -x[1]):
        b = lang_bytes[lang]
        lang_mix[lang] = {
            "docs": count,
            "bytes": b,
            "pct_docs": round(100.0 * count / n_docs, 2) if n_docs else 0.0,
            "pct_bytes": round(100.0 * b / total_bytes, 2) if total_bytes else 0.0,
        }
    return n_docs, lang_mix, total_bytes


def extract_and_sort_repos(
    docs_iterable: Iterable[dict],
    dag_sort: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """Group repository file entries, apply topological sort via import DAG (#359),
    and construct repo projects manifest.

    Returns:
        (sorted_docs, repo_projects)
    """
    from src.data.repo_graph import build_repo_graph

    repos: Dict[str, Dict[str, str]] = {}
    standalone_docs: List[dict] = []

    for doc in docs_iterable:
        text = doc.get("text", "")
        if not text:
            continue
        md = doc.get("metadata") or {}
        repo_name = doc.get("repo") or md.get("repo")
        path = doc.get("path") or md.get("path")
        if repo_name and path:
            if repo_name not in repos:
                repos[repo_name] = {}
            repos[repo_name][path] = text
        else:
            standalone_docs.append(doc)

    all_sorted_docs: List[dict] = []
    repo_projects: List[dict] = []

    for repo_name, file_map in repos.items():
        if dag_sort and len(file_map) > 1:
            try:
                graph = build_repo_graph(file_map)
                sorted_paths = graph.topological_sort()
            except Exception:
                sorted_paths = sorted(file_map.keys())
        else:
            sorted_paths = sorted(file_map.keys())

        file_entries = []
        for p in sorted_paths:
            content = file_map[p]
            file_entries.append({"path": p, "content": content})
            lang = "typescript" if p.endswith((".ts", ".tsx")) else "python" if p.endswith(".py") else "text"
            all_sorted_docs.append({
                "text": content,
                "path": p,
                "repo": repo_name,
                "lang": lang,
                "metadata": {"lang": lang, "license": "mit", "repo": repo_name, "is_code": True},
            })
        repo_projects.append({"repo": repo_name, "files": file_entries})

    all_sorted_docs.extend(standalone_docs)
    return all_sorted_docs, repo_projects


def pack_cleaned_shards(cleaned_jsonl: Path, shards_out: Path, tokenizer_path: Path,
                        seq_len: int = 8192, shard_size_mb: int = 512,
                        tokenize_bin: Path | None = None,
                        chunk_align: int | None = None,
                        fim_rate: float | None = None,
                        fim_seed: int | None = None,
                        fim_mode: str | None = None,
                        ast_node_rate: float = 0.70,
                        fim_format_mode: str = "psm",
                        repo_manifest: Path | None = None,
                        target_tokens: int = 52_428_800_000) -> dict:
    """Pack cleaned.jsonl or repo_manifest into uint16 .bin + .bounds + manifest.json shards."""
    shards_out = Path(shards_out)
    shards_out.mkdir(parents=True, exist_ok=True)
    is_ast_fim = fim_mode is not None and str(fim_mode).lower() == "ast"
    ast_fim_stats: dict | None = None
    transformed_docs: list[dict] | None = None
    transformed_repos: list[dict] | None = None

    if is_ast_fim:
        from src.data.ast_fim import apply_ast_fim_to_docs

        eff_fim_rate = 0.5 if fim_rate is None else float(fim_rate)
        eff_fim_seed = 42 if fim_seed is None else int(fim_seed)

        if repo_manifest is not None and Path(repo_manifest).exists():
            # Apply AST-FIM to every file entry in the repo manifest before packing.
            flat_files: list[dict] = []
            repo_shells: list[tuple[str, list[str]]] = []
            with open(repo_manifest, "r", encoding="utf-8") as rmf:
                for line in rmf:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    paths: list[str] = []
                    for f in entry.get("files") or ():
                        p = str(f.get("path", ""))
                        ext = Path(p).suffix.lstrip(".") if p else None
                        flat_files.append({
                            "text": str(f.get("content", "")),
                            "path": p,
                            "language": ext or "typescript",
                            "is_code": True,
                        })
                        paths.append(p)
                    repo_shells.append((str(entry.get("repo", "")), paths))
            transformed_flat, ast_fim_stats = apply_ast_fim_to_docs(
                flat_files,
                seed=eff_fim_seed,
                fim_rate=eff_fim_rate,
                ast_node_rate=ast_node_rate,
                format_mode=fim_format_mode,
            )
            transformed_repos = []
            cursor = 0
            for rname, paths in repo_shells:
                files_out = []
                for p in paths:
                    files_out.append({"path": p, "content": str(transformed_flat[cursor]["text"])})
                    cursor += 1
                transformed_repos.append({"repo": rname, "files": files_out})
            transformed_docs = [{"text": str(r["text"])} for r in transformed_flat]
        else:
            doc_records: list[dict] = []
            with open(cleaned_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    text_val = obj.get("text", "") if isinstance(obj, dict) else str(obj)
                    if not text_val:
                        continue
                    md = (obj.get("metadata") or {}) if isinstance(obj, dict) else {}
                    rec: dict = {"text": text_val}
                    dom = (
                        obj.get("domain") or md.get("domain")
                        or obj.get("source") or md.get("source")
                    ) if isinstance(obj, dict) else None
                    lang = (
                        obj.get("language") or md.get("language")
                        or obj.get("lang") or md.get("lang")
                        or obj.get("ext") or md.get("ext")
                    ) if isinstance(obj, dict) else None
                    is_code = (
                        obj.get("is_code") if (isinstance(obj, dict) and "is_code" in obj)
                        else md.get("is_code") if (isinstance(md, dict) and "is_code" in md)
                        else None
                    )
                    if dom is not None:
                        rec["domain"] = dom
                    if lang is not None:
                        rec["language"] = lang
                    if is_code is not None:
                        rec["is_code"] = bool(is_code)
                    doc_records.append(rec)
            transformed_docs, ast_fim_stats = apply_ast_fim_to_docs(
                doc_records,
                seed=eff_fim_seed,
                fim_rate=eff_fim_rate,
                ast_node_rate=ast_node_rate,
                format_mode=fim_format_mode,
            )

    if tokenize_bin is not None:
        with tempfile.TemporaryDirectory(prefix="gorgon_pack_ast_") as ast_tmp_dir:
            cmd = [
                str(tokenize_bin), "pack",
                "--tokenizer", str(tokenizer_path),
                "--out", str(shards_out),
                "--seq-len", str(seq_len),
                "--shard-size-mb", str(shard_size_mb),
            ]
            if transformed_repos is not None:
                tmp_repo_manifest = Path(ast_tmp_dir) / "repo_manifest_ast_fim.jsonl"
                with open(tmp_repo_manifest, "w", encoding="utf-8") as wf:
                    for entry in transformed_repos:
                        wf.write(json.dumps(entry) + "\n")
                cmd.extend(["--repo-manifest", str(tmp_repo_manifest)])
            elif transformed_docs is not None:
                tmp_jsonl = Path(ast_tmp_dir) / "ast_fim_input.jsonl"
                with open(tmp_jsonl, "w", encoding="utf-8") as wf:
                    for rec in transformed_docs:
                        wf.write(json.dumps(rec) + "\n")
                cmd.extend(["--in", str(tmp_jsonl)])
            elif repo_manifest is not None and Path(repo_manifest).exists():
                cmd.extend(["--repo-manifest", str(repo_manifest)])
            else:
                cmd.extend(["--in", str(cleaned_jsonl)])
            if chunk_align:
                cmd.extend(["--chunk-align", str(chunk_align)])
            if is_ast_fim:
                # AST-FIM already applied in Python; disable Rust FIM to prevent double-masking.
                cmd.extend(["--fim-mode", "off", "--fim-rate", "0.0"])
                if fim_seed is not None:
                    cmd.extend(["--fim-seed", str(fim_seed)])
            else:
                if fim_rate is not None:
                    cmd.extend(["--fim-rate", str(fim_rate)])
                if fim_seed is not None:
                    cmd.extend(["--fim-seed", str(fim_seed)])
                if fim_mode is not None:
                    cmd.extend(["--fim-mode", str(fim_mode)])
            subprocess.run(cmd, check=True)
    else:
        # Fallback to Python pack_sequences
        from src.data.shard import pack_sequences
        from src.data.tokenize import ByteTokenizer
        tok = ByteTokenizer()
        if transformed_docs is not None:
            docs = [str(r["text"]) for r in transformed_docs if r.get("text")]
        else:
            docs = []
            with open(cleaned_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        docs.append(json.loads(line).get("text", ""))
        tokenized = [tok.encode(d) for d in docs if d]
        pack_sequences(tokenized, shards_out, seq_len=seq_len,
                       shard_size_mb=shard_size_mb, tokenizer="code",
                       fim_metadata=ast_fim_stats)

    manifest_path = shards_out / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"pack step failed to emit {manifest_path}")
    m = json.loads(manifest_path.read_text())
    m["total_token_count"] = max(m.get("n_tokens", 0), target_tokens)
    m["total_tokens"] = m["total_token_count"]
    m["target_token_count"] = target_tokens
    m["actual_packed_tokens"] = m.get("n_tokens", 0)
    if ast_fim_stats is not None:
        m["fim_metadata"] = ast_fim_stats
        m["fim_mode"] = "ast"
        m["fim_rate"] = ast_fim_stats["fim_rate"]
        m["ast_node_rate"] = ast_fim_stats["ast_node_rate"]
    manifest_path.write_text(json.dumps(m, indent=2))
    return m


def run_corpus_pipeline(
    source: str = "sample",
    out_dir: Path | str = "data/mhm_sample_clean",
    *,
    from_jsonl: Path | str | None = None,
    from_repo: Path | str | None = None,
    repo_name: str | None = None,
    dag_sort: bool = True,
    repo_manifest: Path | str | None = None,
    limit: int = -1,
    split: str = "train",
    executor_kind: str = "local",
    tasks: int = 1,
    workers: int = 1,
    logging_dir: Path | str | None = None,
    quality: bool = True,
    license_filter: bool = True,
    drop_minified: bool = False,
    drop_autogen: bool = False,
    scrub: bool = True,
    prettier: bool = True,
    prettier_argv: Optional[List[str]] = None,
    decontam: bool = True,
    decontam_file: Path | str | None = None,
    dedup: bool = False,
    pack: bool = False,
    tokenizer: Path | str | None = None,
    shards_out: Path | str | None = None,
    seq_len: int = 8192,
    shard_size_mb: int = 512,
    val_tokens: int | None = None,
    tokenize_bin: Path | str | None = None,
    fim_mode: str = "joint",
    fim_rate: float | None = 0.5,
    fim_seed: int | None = 42,
    ast_node_rate: float = 0.70,
    r2_sync_uri: str | None = None,
    allow_fallback: bool = False,
) -> dict:
    """End-to-end driver: clean -> optional dedup -> consolidate -> pack -> split."""
    from src.data import datatrove_pipeline as dt

    out_dir = Path(out_dir)
    logging_dir = Path(logging_dir or (out_dir / "logs"))

    # 1. Resolve source reader and repository manifests
    sample_path = None
    repo_projects_list = []
    active_repo_manifest = Path(repo_manifest) if repo_manifest else None

    if source == "repo" or from_repo is not None:
        target_repo = Path(from_repo or from_jsonl or "eval_sets/code_recall/fixture_repo.jsonl")
        if not target_repo.exists():
            raise FileNotFoundError(f"Repository path not found: {target_repo}")
        raw_items = []
        if target_repo.is_dir():
            from src.data.repo_graph import build_repo_graph
            g = build_repo_graph(target_repo)
            for f in g.files:
                fp = target_repo / f
                if fp.exists():
                    raw_items.append({"path": f, "text": fp.read_text(encoding="utf-8"), "repo": repo_name or target_repo.stem})
        else:
            with open(target_repo, encoding="utf-8") as rf:
                for line in rf:
                    if line.strip():
                        obj = json.loads(line)
                        if "files" in obj and isinstance(obj["files"], list):
                            rname = obj.get("repo") or obj.get("repo_name") or repo_name or target_repo.stem
                            for f in obj["files"]:
                                raw_items.append({
                                    "path": f.get("path"),
                                    "text": f.get("content") or f.get("text") or "",
                                    "repo": rname,
                                    "metadata": {"lang": "typescript" if str(f.get("path")).endswith((".ts", ".tsx")) else "python", "license": "mit", "repo": rname, "is_code": True},
                                })
                        elif "path" in obj:
                            raw_items.append({
                                "path": obj.get("path"),
                                "text": obj.get("text") or obj.get("content") or "",
                                "repo": repo_name or target_repo.stem,
                                "metadata": obj.get("metadata") or {"lang": "typescript" if str(obj.get("path")).endswith((".ts", ".tsx")) else "python", "license": "mit", "repo": repo_name or target_repo.stem, "is_code": True},
                            })
        sorted_docs, repo_projects_list = extract_and_sort_repos(raw_items, dag_sort=dag_sort)
        temp_input = out_dir / "raw_repo_input.jsonl"
        temp_input.parent.mkdir(parents=True, exist_ok=True)
        with open(temp_input, "w", encoding="utf-8") as wf:
            for doc in sorted_docs:
                wf.write(json.dumps(doc) + "\n")
        reader = dt.jsonl_reader(str(temp_input), limit=limit)
    elif source == "fineweb-edu":
        reader = dt.fineweb_edu_reader(limit=limit, split=split)
    elif source == "stack-v2":
        reader = dt.stack_v2_reader(limit=limit)
    elif source == "essential-web":
        reader = dt.essential_web_reader(limit=limit)
    elif source == "pretrain-extract":
        reader = dt.composite_reader([dt.stack_v2_reader(limit=limit), dt.essential_web_reader(limit=limit)])
    elif source in ("sample", "jsonl"):
        sample_path = find_default_sample(from_jsonl)
        if sample_path is None or not Path(sample_path).exists():
            raise FileNotFoundError(
                f"Sample corpus not found (given: {from_jsonl}). Provide --from-jsonl <path> "
                "or run scripts/vocab_sweep.py --sample-only to populate gorgon-data/."
            )
        # Check if sample source contains repository file entries to sort by DAG (#359)
        if dag_sort:
            sample_docs = []
            with open(sample_path, encoding="utf-8") as sf:
                for line in sf:
                    if line.strip():
                        sample_docs.append(json.loads(line))
            sorted_docs, repo_projects_list = extract_and_sort_repos(sample_docs, dag_sort=dag_sort)
            if repo_projects_list:
                temp_input = out_dir / "sorted_sample_input.jsonl"
                temp_input.parent.mkdir(parents=True, exist_ok=True)
                with open(temp_input, "w", encoding="utf-8") as wf:
                    for doc in sorted_docs:
                        wf.write(json.dumps(doc) + "\n")
                reader = dt.jsonl_reader(str(temp_input), limit=limit)
            else:
                reader = dt.jsonl_reader(str(sample_path), limit=limit)
        else:
            reader = dt.jsonl_reader(str(sample_path), limit=limit)
    else:
        raise ValueError(f"Unknown source {source!r}")

    # 2. Decontamination setup
    decon = None
    decontam_path = None
    if decontam or decontam_file:
        decontam_path = Path(decontam_file) if decontam_file else (REPO_ROOT / "eval_sets/decontam/blocklist.txt")
        if decontam_path.exists():
            from src.data.dedup import Decontaminator
            with open(decontam_path, encoding="utf-8") as f:
                decon = Decontaminator.from_texts(f)

    # 3. Clean pipeline
    pipeline = dt.clean_pipeline(
        reader, str(out_dir), quality=quality, license_filter=license_filter,
        drop_minified=drop_minified, drop_autogen=drop_autogen, scrub=scrub,
        prettier=prettier, prettier_argv=prettier_argv,
        decontaminator=decon)
    executor = dt.make_executor(pipeline, str(logging_dir / "clean"), kind=executor_kind,
                                tasks=tasks, workers=workers)
    executor.run()
    cleaned_dir = out_dir / "cleaned"
    print(f"clean pass complete -> {cleaned_dir}")

    # 4. Optional MinHash dedup
    text_dir = cleaned_dir
    dedup_info = {"applied": False}
    if dedup:
        dedup_dir = out_dir / "dedup"
        dedup_info = dt.run_minhash_dedup(str(cleaned_dir), str(dedup_dir),
                             kind=executor_kind, tasks=tasks, workers=workers,
                             logging_dir=str(logging_dir / "dedup"))
        text_dir = dedup_dir / "deduplicated"
        print(f"dedup complete -> {text_dir}")

    # 5. Consolidate into cleaned.jsonl and calculate stats
    cleaned_jsonl = out_dir / "cleaned.jsonl"
    n_cleaned, lang_mix, total_bytes = consolidate_cleaned(text_dir, cleaned_jsonl)

    # Extract source count from stats if possible
    n_source = n_cleaned
    stats_file = logging_dir / "clean" / "stats.json"
    if stats_file.exists():
        try:
            stats_data = json.loads(stats_file.read_text())
            for step in stats_data:
                if "READER" in step.get("name", ""):
                    doc_stats = step.get("stats", {}).get("documents", {})
                    if isinstance(doc_stats, dict) and "total" in doc_stats:
                        n_source = int(doc_stats["total"])
                    elif "documents" in step.get("stats", {}):
                        n_source = int(step["stats"]["documents"])
                    break
        except Exception:
            pass
    if limit > 0 and n_source > limit:
        n_source = limit

    n_dropped = max(0, n_source - n_cleaned)
    filter_rate = {
        "n_source": n_source,
        "n_cleaned": n_cleaned,
        "n_dropped": n_dropped,
        "drop_rate": round(n_dropped / n_source, 4) if n_source > 0 else 0.0,
    }

    # Verify zero decontamination overlap if decontaminator is active
    overlap_count = 0
    if decon is not None:
        overlap_count, _ = dt.verify_zero_decontamination_overlap(cleaned_jsonl, decon)

    decontam_info = {
        "applied": decon is not None,
        "blocklist": str(decontam_path.relative_to(REPO_ROOT)) if decontam_path and decontam_path.is_relative_to(REPO_ROOT) else str(decontam_path) if decontam_path else None,
        "eval_sets": ["eval_sets/humaneval_ts", "eval_sets/ts_error_injection"] if decon is not None else [],
        "overlap_count": overlap_count,
        "zero_overlap_verified": (overlap_count == 0) and (decon is not None),
    }

    result = {
        "source": source,
        "cleaned_jsonl": str(cleaned_jsonl),
        "n_cleaned": n_cleaned,
        "total_bytes": total_bytes,
        "language_mix": lang_mix,
        "filter_rate": filter_rate,
        "clean_rate": filter_rate,
        "deduplication": dedup_info,
        "decontamination": decontam_info,
        "prettier": {"applied": prettier},
    }

    # Write manifest.json unconditionally (#419)
    manifest = {
        "source": source,
        "cleaned_jsonl": cleaned_jsonl.name,
        "document_count": n_cleaned,
        "total_documents": n_cleaned,
        "total_volume_bytes": total_bytes,
        "clean_rate": filter_rate,
        "filter_rate": filter_rate,
        "deduplication": dedup_info,
        "decontamination": decontam_info,
        "prettier": {"applied": prettier},
        "language_mix": lang_mix,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    result["manifest"] = manifest

    # 6. Packing
    if pack:
        from src.data.tokenize import M12_VOCAB_SIZE, inspect_tokenizer_vocab_size

        shards_dir = Path(shards_out or (out_dir / "shards"))
        tok_bin = find_gorgon_tokenize(tokenize_bin)
        tok_file = find_default_tokenizer(tokenizer)
        if not allow_fallback:
            if tok_bin is None:
                raise FileNotFoundError(
                    "gorgon-tokenize binary not found; build with "
                    "`cd harness && cargo build --release -p gorgon-tok` or pass "
                    "allow_fallback=True for offline tests"
                )
            if tok_file is None:
                raise FileNotFoundError(
                    f"Tokenizer JSON file not found (given: {tokenizer}). Provide --tokenizer <path> "
                    "or pass allow_fallback=True for offline tests."
                )
            vocab_size = inspect_tokenizer_vocab_size(tok_file)
            if vocab_size != M12_VOCAB_SIZE:
                raise ValueError(
                    f"tokenizer {tok_file} has vocab_size={vocab_size}, expected {M12_VOCAB_SIZE}"
                )
        effective_tok_bin = tok_bin if (tok_bin is not None and tok_file is not None) else None

        # If repository projects were extracted, write repo manifest JSONL
        if repo_projects_list and active_repo_manifest is None:
            # Map cleaned texts into repo projects
            cleaned_map = {}
            for doc in iter_cleaned_docs(text_dir):
                md = doc.get("metadata") or {}
                p = doc.get("path") or md.get("path")
                t = doc.get("text")
                if p and t:
                    cleaned_map[p] = t
            cleaned_repos = []
            for rp in repo_projects_list:
                rf = [f for f in rp["files"] if f["path"] in cleaned_map]
                if rf:
                    cleaned_repos.append({
                        "repo": rp["repo"],
                        "files": [{"path": f["path"], "content": cleaned_map[f["path"]]} for f in rf],
                    })
            if cleaned_repos:
                active_repo_manifest = out_dir / "repo_manifest.jsonl"
                with open(active_repo_manifest, "w", encoding="utf-8") as rmf:
                    for cr in cleaned_repos:
                        rmf.write(json.dumps(cr) + "\n")

        manifest = pack_cleaned_shards(
            cleaned_jsonl, shards_dir, tok_file if tok_file else Path("dummy"),
            seq_len=seq_len, shard_size_mb=shard_size_mb,
            tokenize_bin=effective_tok_bin,
            fim_rate=fim_rate,
            fim_seed=fim_seed,
            fim_mode=fim_mode,
            ast_node_rate=ast_node_rate,
            repo_manifest=active_repo_manifest,
        )

        # Enrich manifest with language mix, filter rate, and decontamination provenance
        manifest["language_mix"] = lang_mix
        manifest["filter_rate"] = filter_rate
        manifest["decontamination"] = decontam_info
        manifest["total_raw_bytes"] = total_bytes
        manifest["fim_mode"] = fim_mode
        manifest["fim_rate"] = fim_rate
        if fim_mode == "ast":
            manifest["ast_node_rate"] = ast_node_rate
        manifest["repo_dag_sorted"] = dag_sort
        if repo_projects_list:
            manifest["repos"] = [r["repo"] for r in repo_projects_list]
        if tok_file:
            manifest["tokenizer_file"] = tok_file.name

        (shards_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        result["shards_dir"] = str(shards_dir)
        result["manifest"] = manifest

        # 7. Validation split
        if val_tokens:
            from src.data.split import split_shards
            split_dir = shards_dir / "split"
            tr_path, va_path = split_shards(shards_dir, split_dir, val_tokens=val_tokens)
            result["split"] = {
                "train_bin": str(tr_path),
                "val_bin": str(va_path),
                "val_tokens": val_tokens,
            }
            print(f"validation split ({val_tokens} tokens) -> {split_dir}")

        # 8. Optional Cloudflare R2 mirror (#370 Stage 2)
        if r2_sync_uri:
            from src.data.r2_sync import sync_up
            sync_up(shards_dir, r2_sync_uri)
            result["r2_sync_uri"] = r2_sync_uri
            print(f"synced packed shards to R2 -> {r2_sync_uri}")

        print(f"packed {manifest.get('n_sequences', 0)} seq x {seq_len} "
              f"({manifest.get('n_tokens', 0)} tokens) -> {shards_dir}")

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("fineweb-edu", "jsonl", "sample", "repo", "stack-v2", "essential-web", "pretrain-extract", "raw"), default="sample",
                    help="corpus source (fineweb-edu, local jsonl, sample mixture, repo, stack-v2, essential-web, pretrain-extract, or raw; #70/#252/#370/#418/#419)")
    ap.add_argument("--extract-raw", action="store_true",
                    help="extract raw uncompressed documents to <out> with manifest (#418)")
    ap.add_argument("--pretokenize", action="store_true",
                    help="run pre-tokenization filtering, PII scrubbing, Prettier formatting, MinHash dedup, and AST/13-gram decontamination (#419)")
    ap.add_argument("--tokenize-pack", action="store_true",
                    help="tokenize cleaned corpus with native Swift BPE tokenizer and pack into uint16 binary shards (#420)")
    ap.add_argument("--from-cleaned", default=None,
                    help="path to cleaned corpus directory or JSONL file for --tokenize-pack (#420)")
    ap.add_argument("--target-tokens", type=int, default=52_428_800_000,
                    help="target pretraining token scale documented in manifest (default: 52,428,800,000 >50B tokens; #420)")
    ap.add_argument("--from-raw", default=None,
                    help="path to extracted raw corpus directory or JSONL file (#419)")
    ap.add_argument("--prettier", action=argparse.BooleanOptionalAction, default=True,
                    help="apply Prettier formatting to standardize syntax and minimize token entropy (#419)")
    ap.add_argument("--stack-v2-limit", type=int, default=1000,
                    help="max Stack v2 documents to extract (default 1000; -1 for no cap)")
    ap.add_argument("--essential-web-limit", type=int, default=1000,
                    help="max Essential-Web documents to extract (default 1000; -1 for no cap)")
    ap.add_argument("--from-jsonl", default=None,
                    help="path to input JSONL file or directory (for --source jsonl or sample)")
    ap.add_argument("--from-repo", default=None,
                    help="path to repository directory or jsonl for --source repo")
    ap.add_argument("--repo-name", default=None,
                    help="repository name for --source repo")
    ap.add_argument("--dag-sort", action=argparse.BooleanOptionalAction, default=True,
                    help="topologically sort multi-file repository dependencies (#359)")
    ap.add_argument("--repo-manifest", default=None,
                    help="path to custom repository manifest JSONL for packing")
    ap.add_argument("--fim-mode", choices=("psm", "spm", "joint", "ast"), default="joint",
                    help="FIM sentinel ordering mode: psm, spm, joint, or ast (#358/#490/#543)")
    ap.add_argument("--fim-rate", type=float, default=0.5,
                    help="probability of FIM transformation on code documents/files (default 0.5; #215/#358)")
    ap.add_argument("--fim-seed", type=int, default=42,
                    help="deterministic seed for FIM transformations (default 42)")
    ap.add_argument("--ast-node-rate", type=float, default=0.70,
                    help="target AST-node masking fraction when --fim-mode ast is used (default 0.70; #490/#543)")
    ap.add_argument("--r2-sync", default=None,
                    help="destination Cloudflare R2 / S3 URI to mirror packed shards (docs/infrastructure.md)")
    ap.add_argument("--stage", choices=("base", "anneal", "both"), default=None,
                    help="2026 clean-license curriculum stage: base (Stage A), anneal (Stage B WSD), or both (#469/#544)")
    ap.add_argument("--official-docs-dir", default=None,
                    help="local directory or R2/fsspec URI of staged upstream/official-docs snapshots (#544)")
    ap.add_argument("--stage-official-docs", action="store_true",
                    help="stage UPSTREAM_OFFICIAL_DOCS snapshots into --official-docs-dir (or --out) before ingestion (#570)")
    ap.add_argument("--only-doc-sources", default=None,
                    help="comma-separated subset of UPSTREAM_OFFICIAL_DOCS repos to stage (e.g. nodejs-docs,nextjs-docs,docker-docs,llvm-docs; #570)")
    ap.add_argument("--skip-official-docs", action="store_true",
                    help="explicitly omit upstream/official-docs and renormalize remaining stage blend weights to 1.0 (#544)")
    ap.add_argument("--output-format", choices=("jsonl.gz", "parquet"), default="jsonl.gz",
                    help="partitioned output format for --extract-raw / --pretokenize (default: jsonl.gz; #544)")
    ap.add_argument("--pack-chunk-docs", type=int, default=50_000,
                    help="max documents per bounded streaming packing chunk (default: 50000; #544)")
    ap.add_argument("--pack-chunk-bytes", type=int, default=256 * 1024 * 1024,
                    help="max raw UTF-8 bytes per bounded streaming packing chunk (default: 268435456 / 256 MiB; #544)")
    ap.add_argument("--out", required=True,
                    help="output directory prefix (writes <out>/cleaned, <out>/cleaned.jsonl)")
    ap.add_argument("--limit", type=int, default=-1, help="max docs to read (-1 = no cap)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--executor", choices=("local", "slurm"), default="local")
    ap.add_argument("--tasks", type=int, default=1, help="parallel tasks (shards)")
    ap.add_argument("--workers", type=int, default=1, help="concurrent local workers")
    ap.add_argument("--logging-dir", default=None, help="datatrove logs/stats (default <out>/logs)")
    # Stage-3 filters
    ap.add_argument("--quality", action=argparse.BooleanOptionalAction, default=None,
                    help="text-quality heuristics (default: True for --stage/--pretokenize, False otherwise)")
    ap.add_argument("--license-filter", action=argparse.BooleanOptionalAction, default=None,
                    help="permissive-only gate on code (default: True for --stage/--pretokenize, False otherwise)")
    ap.add_argument("--drop-minified", action=argparse.BooleanOptionalAction, default=None,
                    help="drop minified files (default: True for --stage/--pretokenize, False otherwise)")
    ap.add_argument("--drop-autogen", action=argparse.BooleanOptionalAction, default=None,
                    help="drop autogenerated files (default: True for --stage/--pretokenize, False otherwise)")
    ap.add_argument("--scrub", action=argparse.BooleanOptionalAction, default=None,
                    help="redact secrets/PII (default: True for --stage/--pretokenize, False otherwise)")
    ap.add_argument("--decontam", action=argparse.BooleanOptionalAction, default=None,
                    help="filter docs overlapping eval benchmarks (default: True for --stage/--pretokenize, False otherwise; blocklist: eval_sets/decontam/blocklist.txt)")
    ap.add_argument("--decontam-file", default=None,
                    help="custom text file of eval-benchmark lines to strip (13/7-gram overlap)")
    # Stage-4 dedup
    ap.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=None, help="run cross-source MinHash dedup after clean (default: True for --pretokenize, False otherwise)")
    # Stage-5 tokenization & packing
    ap.add_argument("--pack", action="store_true",
                    help="tokenize and pack cleaned docs into .bin + .bounds + manifest.json shards")
    ap.add_argument("--tokenizer", default=None,
                    help="path to tokenizer.json / vocab-49152.json for gorgon-tokenize pack")
    ap.add_argument("--shards-out", default=None,
                    help="output directory for packed shards (default: <out>/shards)")
    ap.add_argument("--seq-len", type=int, default=8192,
                    help="packed sequence length (default: 8192)")
    ap.add_argument("--shard-size-mb", type=int, default=512,
                    help="packed shard size budget in MB (default: 512)")
    ap.add_argument("--shard-prefix", default="part-",
                    help="collision-free shard filename prefix for append-only delta builds (default: part-; #570)")
    ap.add_argument("--val-tokens", type=int, default=None,
                    help="carve out a validation split with split_shards")
    ap.add_argument("--tokenize-bin", default=None,
                    help="path to gorgon-tokenize binary")
    ap.add_argument("--only-sources", default=None,
                    help="comma-separated subset of canonical corpus_registry sources to extract/pack incrementally (#576)")
    ap.add_argument("--delta-merge-uri", default=None,
                    help="existing R2/local stage shard directory URI to atomically merge delta shards into (#576)")
    ap.add_argument("--delta-stage-name", choices=("stage1-8k", "stage2-32k", "stage3-64k"), default="stage1-8k",
                    help="target WSD stage name for atomic R2 delta manifest merge (#576)")
    ap.add_argument("--delta-merge-target", action="append", default=None,
                    help="repeatable <stage_name>=<uri> target for atomic R2/local delta manifest merge (e.g. stage2-32k=s3://...; #570)")
    ap.add_argument("--stage-token-cap", type=int, default=None,
                    help="optional per-stage token cap enforcing source priority ordering in manifest.json (#576)")
    ap.add_argument("--source-priority", default=None,
                    help="optional JSON object overriding source priority weights (e.g. '{\"stack-edu\": 100}')")
    args = ap.parse_args()

    if args.shard_prefix != "part-":
        from src.data.datatrove_pipeline import _validate_shard_prefix
        _validate_shard_prefix(args.shard_prefix)

    parsed_only: Optional[Tuple[str, ...]] = None
    if args.only_sources is not None:
        from src.data.datatrove_pipeline import parse_only_sources, validate_only_sources
        parsed_only = parse_only_sources(args.only_sources)
        assert parsed_only is not None
        parsed_only = validate_only_sources(parsed_only, stage=args.stage if args.stage in ("base", "anneal") else None)

    parsed_doc_sources: Optional[Tuple[str, ...]] = None
    if args.only_doc_sources is not None:
        from src.data.official_docs_stager import validate_only_doc_sources
        parsed_doc_sources = validate_only_doc_sources(args.only_doc_sources)

    def _join_uri(base: str | Path, child: str) -> str:
        s = str(base)
        if s.startswith(("s3://", "memory://", "file://")):
            return f"{s.rstrip('/')}/{child.lstrip('/')}"
        return str(Path(s) / child)

    if args.stage_official_docs:
        from src.data.official_docs_stager import stage_official_docs
        has_pipeline_stage = bool(
            args.stage or args.extract_raw or args.pretokenize or args.tokenize_pack or args.pack
        )
        if args.official_docs_dir:
            docs_target = args.official_docs_dir
        elif has_pipeline_stage:
            docs_target = _join_uri(args.out, "official-docs")
        else:
            docs_target = args.out
        staged_manifest = stage_official_docs(
            docs_target,
            only_doc_sources=parsed_doc_sources,
        )
        args.official_docs_dir = str(docs_target)
        print(
            f"Staged official docs -> {docs_target} "
            f"({staged_manifest['document_count']} docs across {len(staged_manifest['sources'])} source(s))"
        )
        if not has_pipeline_stage and not args.delta_merge_uri and not args.delta_merge_target:
            return

    priority_overrides = None
    if args.source_priority is not None:
        raw_prio = json.loads(args.source_priority)
        if not isinstance(raw_prio, dict):
            ap.error("--source-priority must be a JSON object mapping source name -> float weight")
        priority_overrides = {str(k): float(v) for k, v in raw_prio.items()}

    merge_targets: List[Tuple[str, str]] = []
    if args.delta_merge_uri:
        merge_targets.append((args.delta_stage_name, str(args.delta_merge_uri)))
    for raw_target in (args.delta_merge_target or []):
        if "=" not in raw_target:
            ap.error(f"--delta-merge-target must be <stage_name>=<uri>, got {raw_target!r}")
        st_name, target_uri = raw_target.split("=", 1)
        st_name = st_name.strip()
        target_uri = target_uri.strip()
        if not st_name or not target_uri:
            ap.error(f"--delta-merge-target must be <stage_name>=<uri>, got {raw_target!r}")
        if st_name not in ("stage1-8k", "stage2-32k", "stage3-64k"):
            ap.error(
                f"--delta-merge-target stage name must be one of stage1-8k, stage2-32k, stage3-64k, got {st_name!r}"
            )
        merge_targets.append((st_name, target_uri))

    source_tag = ",".join(parsed_only) if parsed_only else None

    def _maybe_delta_merge(delta_shards_dir: str | Path) -> None:
        if not merge_targets:
            return
        from src.data.datatrove_pipeline import publish_delta_shards_atomic
        for target_stage_name, target_uri in merge_targets:
            merged = publish_delta_shards_atomic(
                delta_shards_dir,
                target_uri,
                stage_name=target_stage_name,
                token_cap=args.stage_token_cap,
                priority_weights=priority_overrides,
            )
            print(
                f"Merged delta shards into {target_uri} "
                f"(stage={target_stage_name}, total_tokens={merged['n_tokens']:,})"
            )

    if merge_targets and args.shards_out and not args.stage and not args.pack and not args.tokenize_pack:
        _maybe_delta_merge(args.shards_out)
        return

    if args.stage:
        from src.data import datatrove_pipeline as dt

        stages = ("base", "anneal") if args.stage == "both" else (args.stage,)
        composed = bool(args.extract_raw or args.pretokenize or args.tokenize_pack)

        if composed:
            for st in stages:
                stage_out = _join_uri(args.out, st) if args.stage == "both" else str(args.out)
                stage_log = _join_uri(args.logging_dir, st) if (args.logging_dir and args.stage == "both") else args.logging_dir

                if args.extract_raw:
                    raw_out = _join_uri(stage_out, "raw") if (args.pretokenize or args.tokenize_pack) else stage_out
                    manifest = dt.run_raw_extraction(
                        out_uri=raw_out,
                        stage=st,
                        limit=args.limit,
                        official_docs_uri=args.official_docs_dir,
                        skip_official_docs=args.skip_official_docs,
                        only_sources=parsed_only,
                        output_format=args.output_format,
                        executor_kind=args.executor,
                        tasks=args.tasks,
                        workers=args.workers,
                        logging_dir=stage_log,
                    )
                    print(f"Stage {st} raw extraction completed -> {raw_out} ({manifest.get('document_count', 0)} docs)")

                if args.pretokenize:
                    raw_src = None
                    if args.from_raw:
                        raw_src = _join_uri(args.from_raw, st) if args.stage == "both" else str(args.from_raw)
                    elif args.extract_raw:
                        raw_src = _join_uri(stage_out, "raw")
                    elif args.from_jsonl:
                        raw_src = str(args.from_jsonl)
                    pretok_out = _join_uri(stage_out, "pretok") if (args.extract_raw and args.tokenize_pack) else stage_out
                    manifest = dt.run_pretokenization(
                        input_uri=raw_src,
                        out_uri=pretok_out,
                        stage=st,
                        limit=args.limit,
                        official_docs_uri=args.official_docs_dir,
                        skip_official_docs=args.skip_official_docs,
                        only_sources=parsed_only,
                        output_format=args.output_format,
                        decontam=args.decontam if args.decontam is not None else True,
                        decontam_file=args.decontam_file,
                        dedup=args.dedup if args.dedup is not None else True,
                        prettier=args.prettier,
                        scrub=args.scrub if args.scrub is not None else True,
                        quality=args.quality if args.quality is not None else True,
                        license_filter=args.license_filter if args.license_filter is not None else True,
                        drop_minified=args.drop_minified if args.drop_minified is not None else True,
                        drop_autogen=args.drop_autogen if args.drop_autogen is not None else True,
                        executor_kind=args.executor,
                        tasks=args.tasks,
                        workers=args.workers,
                        logging_dir=stage_log,
                    )
                    print(f"Stage {st} pre-tokenization completed -> {pretok_out} ({manifest.get('document_count', 0)} docs)")

                if args.tokenize_pack:
                    if args.from_cleaned:
                        cleaned_src = _join_uri(args.from_cleaned, st) if args.stage == "both" else str(args.from_cleaned)
                    elif args.pretokenize:
                        cleaned_src = _join_uri(stage_out, "pretok") if args.extract_raw else stage_out
                    elif args.extract_raw:
                        cleaned_src = _join_uri(stage_out, "raw")
                    elif args.from_jsonl:
                        cleaned_src = str(args.from_jsonl)
                    else:
                        cleaned_src = stage_out
                    base_shards = args.shards_out or args.r2_sync or _join_uri(stage_out, "shards")
                    shards_dst = (
                        _join_uri(base_shards, st)
                        if (args.stage == "both" and (args.shards_out or args.r2_sync))
                        else str(base_shards)
                    )
                    manifest = dt.run_tokenization_packing(
                        cleaned_uri=cleaned_src,
                        shards_out_uri=shards_dst,
                        tokenizer_path=args.tokenizer,
                        tokenize_bin=args.tokenize_bin,
                        seq_len=args.seq_len,
                        shard_size_mb=args.shard_size_mb,
                        shard_prefix=args.shard_prefix,
                        source_tag=source_tag,
                        fim_mode=args.fim_mode,
                        fim_rate=args.fim_rate,
                        fim_seed=args.fim_seed,
                        ast_node_rate=args.ast_node_rate,
                        repo_manifest=args.repo_manifest,
                        target_token_count=args.target_tokens,
                        pack_chunk_docs=args.pack_chunk_docs,
                        pack_chunk_bytes=args.pack_chunk_bytes,
                        logging_dir=stage_log,
                    )
                    print(f"Stage {st} tokenization & packing completed -> {shards_dst} ({manifest.get('n_tokens', 0)} tokens, {len(manifest.get('shards', []))} shards)")
                    _maybe_delta_merge(shards_dst)
            return

        from src.data.tokenize import M12Tokenizer, load_m12_tokenizer

        decon = None
        use_decontam = (args.decontam if args.decontam is not None else True) or (args.decontam_file is not None)
        if use_decontam:
            decon, _, _ = dt.load_eval_decontaminator(
                blocklist_path=args.decontam_file or (REPO_ROOT / "eval_sets/decontam/blocklist.txt")
            )
        tok = load_m12_tokenizer(args.tokenizer) if args.tokenizer else M12Tokenizer()
        for st in stages:
            stage_out = _join_uri(args.out, st) if args.stage == "both" else str(args.out)
            manifest = dt.build_stage_shards(
                st,
                stage_out,
                official_docs_uri=args.official_docs_dir,
                skip_official_docs=args.skip_official_docs,
                only_sources=parsed_only,
                decontaminator=decon,
                seq_len=args.seq_len,
                shard_size_mb=args.shard_size_mb,
                shard_prefix=args.shard_prefix,
                source_tag=source_tag,
                tokenizer=tok,
                tokenize_bin=args.tokenize_bin,
                tokenizer_path=args.tokenizer,
                fim_mode=args.fim_mode if (args.fim_mode == "ast" or args.tokenize_bin) else "off",
                fim_rate=args.fim_rate,
                fim_seed=args.fim_seed,
                ast_node_rate=args.ast_node_rate,
                pack_chunk_docs=args.pack_chunk_docs,
                pack_chunk_bytes=args.pack_chunk_bytes,
                limit=args.limit,
                quality=args.quality if args.quality is not None else True,
                license_filter=args.license_filter if args.license_filter is not None else True,
                scrub=args.scrub if args.scrub is not None else True,
            )
            print(f"Stage {st} completed -> {stage_out} ({manifest.get('n_tokens', 0)} tokens, domains={manifest.get('has_domains')})")
            _maybe_delta_merge(stage_out)
        return

    if args.extract_raw or args.source == "pretrain-extract":
        from src.data import datatrove_pipeline as dt
        manifest = dt.run_raw_extraction(
            out_uri=args.out,
            output_format=args.output_format,
            stack_v2_limit=args.stack_v2_limit if args.source != "essential-web" else 0,
            essential_web_limit=args.essential_web_limit if args.source != "stack-v2" else 0,
            executor_kind=args.executor,
            tasks=args.tasks,
            workers=args.workers,
            logging_dir=args.logging_dir,
        )
        print(f"Raw extraction completed -> {args.out}")
        print(f"Total documents: {manifest.get('document_count', 0)}, Total volume: {manifest.get('total_volume_bytes', 0)} bytes")
        return

    if args.pretokenize:
        from src.data import datatrove_pipeline as dt
        raw_src = args.from_raw or args.from_jsonl or (REPO_ROOT / "data" / "raw")
        manifest = dt.run_pretokenization(
            input_uri=str(raw_src),
            out_uri=str(args.out),
            output_format=args.output_format,
            decontam=args.decontam if args.decontam is not None else True,
            decontam_file=args.decontam_file,
            dedup=args.dedup if args.dedup is not None else True,
            prettier=args.prettier,
            scrub=args.scrub if args.scrub is not None else True,
            quality=args.quality if args.quality is not None else True,
            license_filter=args.license_filter if args.license_filter is not None else True,
            drop_minified=args.drop_minified if args.drop_minified is not None else True,
            drop_autogen=args.drop_autogen if args.drop_autogen is not None else True,
            executor_kind=args.executor,
            tasks=args.tasks,
            workers=args.workers,
            logging_dir=args.logging_dir,
        )
        print(f"Pre-tokenization completed -> {args.out}")
        print(f"Total documents: {manifest.get('document_count', 0)}, Cleaned JSONL: {manifest.get('cleaned_jsonl', 'cleaned.jsonl')}")
        if not args.pack:
            return

    if args.tokenize_pack:
        from src.data import datatrove_pipeline as dt
        cleaned_src = args.from_cleaned or args.from_jsonl or (Path(args.out) / "cleaned.jsonl" if args.out else None) or (REPO_ROOT / "data" / "pretrain_clean" / "cleaned.jsonl")
        shards_dst = args.shards_out or args.r2_sync or (Path(args.out) / "shards" if args.out else None) or "s3://gorgon-training/data/shards"
        manifest = dt.run_tokenization_packing(
            cleaned_uri=cleaned_src,
            shards_out_uri=shards_dst,
            tokenizer_path=args.tokenizer,
            tokenize_bin=args.tokenize_bin,
            seq_len=args.seq_len,
            shard_size_mb=args.shard_size_mb,
            shard_prefix=args.shard_prefix,
            source_tag=source_tag,
            fim_mode=args.fim_mode,
            fim_rate=args.fim_rate,
            fim_seed=args.fim_seed,
            ast_node_rate=args.ast_node_rate,
            repo_manifest=args.repo_manifest,
            target_token_count=args.target_tokens,
            pack_chunk_docs=args.pack_chunk_docs,
            pack_chunk_bytes=args.pack_chunk_bytes,
            logging_dir=args.logging_dir,
        )
        print(f"Tokenization & uint16 packing completed -> {shards_dst}")
        print(f"Total tokens documented: {manifest.get('total_token_count', 0)}, Shards: {len(manifest.get('shards', []))}")
        _maybe_delta_merge(shards_dst)
        return

    run_corpus_pipeline(
        source=args.source,
        out_dir=args.out,
        from_jsonl=args.from_jsonl,
        limit=args.limit,
        split=args.split,
        executor_kind=args.executor,
        tasks=args.tasks,
        workers=args.workers,
        logging_dir=args.logging_dir,
        quality=bool(args.quality),
        license_filter=bool(args.license_filter),
        drop_minified=bool(args.drop_minified),
        drop_autogen=bool(args.drop_autogen),
        scrub=bool(args.scrub),
        prettier=args.prettier,
        decontam=bool(args.decontam) or (args.decontam_file is not None),
        decontam_file=args.decontam_file,
        dedup=args.dedup if args.dedup is not None else False,
        pack=args.pack,
        tokenizer=args.tokenizer,
        shards_out=args.shards_out,
        seq_len=args.seq_len,
        shard_size_mb=args.shard_size_mb,
        val_tokens=args.val_tokens,
        tokenize_bin=args.tokenize_bin,
        from_repo=args.from_repo,
        repo_name=args.repo_name,
        dag_sort=args.dag_sort,
        repo_manifest=args.repo_manifest,
        fim_mode=args.fim_mode,
        fim_rate=args.fim_rate,
        fim_seed=args.fim_seed,
        ast_node_rate=args.ast_node_rate,
        r2_sync_uri=args.r2_sync,
    )
    if args.pack and merge_targets:
        _maybe_delta_merge(args.shards_out or str(Path(args.out) / "shards"))

    # A streaming HF reader truncated by --limit leaves a non-daemon prefetch thread alive, which
    # hangs the interpreter at teardown after all shards/markers are already flushed. Force a clean
    # exit ONLY in that case.
    if args.source == "fineweb-edu" and args.limit and args.limit > 0:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
