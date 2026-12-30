"""FSDP2 + expert-parallel `torchrun` entry point (#271, #430, #431) — the CUDA-only twin
of `scripts/train.py`, for production multi-GPU distributed pretraining.

    torchrun --standalone --nproc_per_node=N scripts/train_dist.py \\
        --config config/code-large-a.yaml --data data/shards --ep-size E \\
        --out runs/mvp --total-tokens 50_000_000_000 \\
        --lr-schedule wsd --decay-frac 0.2 --decay-shape cosine \\
        --freeze-router-bias-at-decay \\
        --r2-ckpt-uri s3://gorgon-training/ckpt/mvp

`N` ranks split into `dp_size = N // ep_size` data-parallel FSDP2 replicas, each an
`ep_size`-way expert-parallel shard (`ParallelConfig`, `src/train/parallel.py`).
`ep_size` must divide both `N` and the config's `n_experts`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import uuid
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config/toy-moe-dist.yaml"))
    ap.add_argument("--data", type=Path, default=None,
                    help="dir with train.bin/val.bin or sharded manifest.json/part-*.bin")
    ap.add_argument("--data-uri", type=str, default=None,
                    help="optional remote fsspec/R2 URI to bootstrap --data on rank 0 (or stream with --stream-r2-shards)")
    ap.add_argument("--stream-r2-shards", action="store_true",
                    help="stream packed shards on demand from --data-uri via bounded local LRU cache")
    ap.add_argument("--r2-cache-dir", type=Path, default=None,
                    help="local cache directory for --stream-r2-shards (default: <out>/shard_cache/rank_<rank>)")
    ap.add_argument("--r2-cache-max-shards", type=int, default=2,
                    help="maximum cached shard .bin files when streaming from R2 (default: 2)")
    ap.add_argument("--r2-prefetch-workers", type=int, default=2,
                    help="background prefetch threads for --stream-r2-shards (default: 2)")
    ap.add_argument("--r2-cache-shared", action=argparse.BooleanOptionalAction, default=False,
                    help="share one node-level NVMe shard cache across local ranks with flock dedup "
                         "(default: False for per-rank rank_<rank> dirs; pass --r2-cache-shared on multi-GPU nodes)")
    ap.add_argument("--verify-manifest", action="store_true",
                    help="verify shard manifest.json SHA-256 checksums (on rank 0 upfront or per-shard when streaming)")
    ap.add_argument("--out", type=Path, default=Path("runs/dist"))
    ap.add_argument("--ep-size", type=int, default=1,
                    help="expert-parallel degree; must divide both --nproc_per_node "
                         "and the config's n_experts")
    ap.add_argument("--ep-decoupled-dp", action="store_true",
                    help="2D DeviceMesh mode: keep non-MoE layers data-parallel across all "
                         "world_size ranks while sharding MoE experts across --ep-size (#619)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--total-steps", type=int)
    g.add_argument("--total-tokens", type=int)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--global-tokens-per-step", type=int, default=None,
                    help="pinned global_tokens_per_step invariant across elastic host resumes (#621)")
    ap.add_argument("--base-lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine")
    ap.add_argument("--decay-frac", type=float, default=0.2,
                    help="WSD: fraction of total_steps spent decaying")
    ap.add_argument("--decay-shape", choices=("sqrt", "cosine", "linear"), default="sqrt",
                    help="WSD decay curve shape ('sqrt' default or 'cosine' per #432)")
    ap.add_argument("--decay-replay-ratio", type=float, default=0.0,
                    help="WSD decay-phase general-knowledge replay ratio (0.0 = off)")
    ap.add_argument("--replay-data-dir", type=Path, default=None,
                    help="directory with general-knowledge replay shards")
    ap.add_argument("--freeze-router-bias-at-decay", action="store_true",
                    help="freeze MoE Load-Free Balancing bias updates during WSD decay phase")
    ap.add_argument("--curriculum", type=str, default=None,
                    help="length curriculum (#216): 'until_frac:seq_len[:batch_size],...'")
    ap.add_argument("--ignore-data-state", action="store_true",
                    help="discard saved dataloader position on resume (escape hatch)")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="0 disables periodic val eval")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--ckpt-every-minutes", type=float, default=None,
                    help="optional wall-clock atomic R2 checkpoint cadence in minutes (e.g. 15.0)")
    ap.add_argument("--skip-intermediate-portable", action="store_true",
                    help="skip gather_portable_state_dict + weights.safetensors export on intermediate checkpoints (still saves full DCP + final portable weights)")
    ap.add_argument("--async-dcp", action=argparse.BooleanOptionalAction, default=False,
                    help="use asynchronous PyTorch DCP saving (dcp.async_save + cached plans, #616)")
    ap.add_argument("--dcp-double-buffer", action=argparse.BooleanOptionalAction, default=False,
                    help="rotate DCP checkpoints between dcp-slot-a/dcp-slot-b with atomic DCP_LATEST (#616)")
    ap.add_argument("--dp-mode", choices=("fsdp2", "ddp"), default="fsdp2",
                    help="data-parallel strategy: fsdp2 (default, sharded) or ddp (replicated, zero all-gather)")
    ap.add_argument("--reshard-after-forward", action="store_true",
                    help="ZeRO-3-equivalent (default: ZeRO-2, keep params materialized "
                         "after forward — see cuda_distributed.wrap_backbone)")
    ap.add_argument("--grad-checkpoint-mode", choices=("full", "every_2", "moe_only", "sac", "none"),
                    default=None,
                    help="override config grad_checkpoint_mode (SAC): full | every_2 | moe_only | sac | none")
    ap.add_argument("--grad-checkpoint-layers", type=int, default=None,
                    help="checkpoint only the first K layers (0..n_layers) to trade spare VRAM for throughput")
    ap.add_argument("--fsdp-reduce-dtype", choices=("fp32", "bf16"), default="fp32",
                    help="FSDP2 reduce_scatter gradient dtype (default: fp32; bf16 halves MoE comm bytes)")
    ap.add_argument("--moe-fused-3d", action="store_true",
                    help="enable pre-stacked 3D MoE expert weights for zero-copy grouped_mm and zero-comm FSDP2 Muon")
    ap.add_argument("--fp8", action="store_true",
                    help="enable Hopper SM 9.0+ FP8 training (torchao Float8Linear + torch._scaled_grouped_mm)")
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="override Mamba-2 SSD chunk_size (e.g. 64, 128, 256)")
    ap.add_argument("--compile-mode",
                    choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
                    default=None,
                    help="override torch.compile mode (default: config torch_compile_mode)")
    ap.add_argument("--profile-steps", type=int, default=0,
                    help="rank-0 torch.profiler capture for N steps after 1 warmup step (0 = off)")
    ap.add_argument("--profile-trace", action="store_true",
                    help="also export Chrome trace JSON (<out>/profiler_trace.json) when --profile-steps > 0")
    ap.add_argument("--r2-compile-cache-uri", type=str, default=None,
                    help="optional s3:// or local URI to persist TorchInductor + Triton compile caches across spot restarts (#632)")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init", type=Path, default=None,
                    help="portable base weights (.safetensors) to initialize from (ignored on resume)")
    ap.add_argument("--r2-ckpt-uri", type=str, default=None,
                    help="remote fsspec/R2 URI for startup checkpoint restore and async background sync")
    ap.add_argument("--immutable-r2-commits", action=argparse.BooleanOptionalAction, default=None,
                    help="publish immutable SHA-256 commit-<step>-<token> dirs with lease fencing "
                         "(default: enabled when --r2-ckpt-uri is set, #621)")
    ap.add_argument("--r2-retain-commits", type=int, default=2,
                    help="number of recent verified immutable R2 commits to retain (default: 2)")
    ap.add_argument("--r2-milestone-tag", type=str, default=None,
                    help="optional named milestone tag to pin on the final commit (e.g. 0.1.0-stable-27B)")
    ap.add_argument("--r2-lease-ttl-seconds", type=float, default=600.0,
                    help="TTL in seconds for the single-writer R2 fencing lease (default: 600.0)")
    ap.add_argument("--r2-owner-id", type=str, default=None,
                    help="optional single-writer lease owner_id override (default: generated run-<uuid>)")
    ap.add_argument("--r2-host-id", type=str, default=None,
                    help="optional single-writer lease host_id override (default: socket.gethostname())")
    ap.add_argument("--r2-heartbeat-uri", type=str, default=None,
                    help="remote fsspec/R2 URI for lifecycle heartbeat mirroring (default: <r2-ckpt-uri>/heartbeat.json)")
    ap.add_argument("--no-r2-heartbeat", action="store_true",
                    help="disable remote R2 heartbeat mirroring even when --r2-ckpt-uri is set")
    ap.add_argument("--r2-sync-retries", type=int, default=3,
                    help="max transient retry attempts for background R2 checkpoint sync (default: 3)")
    ap.add_argument("--r2-sync-backoff", type=float, default=1.0,
                    help="base exponential backoff seconds between background R2 sync retries (default: 1.0)")
    ap.add_argument("--heartbeat-file", type=Path, default=None,
                    help="lifecycle heartbeat JSON path (default: <out>/heartbeat.json)")
    ap.add_argument("--max-budget-usd", type=float, default=None,
                    help="optional cumulative USD budget ceiling for cooperative stop + checkpoint")
    ap.add_argument("--hourly-rate-usd", type=float, default=0.0,
                    help="instance hourly USD rate used to estimate spend against --max-budget-usd")
    ap.add_argument("--max-runtime-seconds", type=float, default=None,
                    help="optional wall-clock runtime ceiling in seconds")
    ap.add_argument("--max-runtime-hours", type=float, default=None,
                    help="optional wall-clock runtime ceiling in hours (mutually exclusive with --max-runtime-seconds)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tracker", choices=("jsonl", "trackio"), default="jsonl",
                    help="experiment tracking backend ('jsonl' default or 'trackio' local SQLite/Parquet + JSONL)")
    ap.add_argument("--trackio-project", type=str, default="gorgon",
                    help="Trackio project name when --tracker trackio is enabled")
    ap.add_argument("--trackio-run-name", type=str, default=None,
                    help="Trackio run name (default: --out directory name)")
    ap.add_argument("--trackio-db", type=Path, default=None,
                    help="local SQLite path for TrackioLogger (default: <out>/trackio_metrics.sqlite)")
    args = ap.parse_args()
    if args.r2_cache_max_shards < 1:
        ap.error(f"--r2-cache-max-shards must be >= 1, got {args.r2_cache_max_shards}")
    if args.r2_sync_retries < 0:
        ap.error(f"--r2-sync-retries must be >= 0, got {args.r2_sync_retries}")
    if not math.isfinite(args.r2_sync_backoff) or args.r2_sync_backoff < 0.0:
        ap.error(f"--r2-sync-backoff must be finite and >= 0, got {args.r2_sync_backoff}")
    if args.r2_retain_commits < 1:
        ap.error(f"--r2-retain-commits must be >= 1, got {args.r2_retain_commits}")
    if not math.isfinite(args.r2_lease_ttl_seconds) or args.r2_lease_ttl_seconds <= 0.0:
        ap.error(f"--r2-lease-ttl-seconds must be finite and > 0, got {args.r2_lease_ttl_seconds}")
    if args.global_tokens_per_step is not None and args.global_tokens_per_step < 1:
        ap.error(f"--global-tokens-per-step must be >= 1, got {args.global_tokens_per_step}")
    if args.max_runtime_hours is not None and args.max_runtime_seconds is not None:
        ap.error("--max-runtime-hours and --max-runtime-seconds are mutually exclusive")
    if args.max_runtime_hours is not None:
        if not math.isfinite(args.max_runtime_hours) or args.max_runtime_hours <= 0.0:
            ap.error(f"--max-runtime-hours must be finite and > 0, got {args.max_runtime_hours}")
        args.max_runtime_seconds = float(args.max_runtime_hours) * 3600.0
    elif args.max_runtime_seconds is not None:
        if not math.isfinite(args.max_runtime_seconds) or args.max_runtime_seconds <= 0.0:
            ap.error(f"--max-runtime-seconds must be finite and > 0, got {args.max_runtime_seconds}")
    if not math.isfinite(args.hourly_rate_usd) or args.hourly_rate_usd < 0.0:
        ap.error(f"--hourly-rate-usd must be finite and >= 0, got {args.hourly_rate_usd}")
    if args.chunk_size is not None and args.chunk_size < 1:
        ap.error(f"--chunk-size must be >= 1, got {args.chunk_size}")
    if args.profile_steps < 0:
        ap.error(f"--profile-steps must be >= 0, got {args.profile_steps}")
    if args.dp_mode == "ddp" and args.reshard_after_forward:
        ap.error("--reshard-after-forward is only valid with --dp-mode fsdp2")
    if args.max_budget_usd is not None:
        if not math.isfinite(args.max_budget_usd) or args.max_budget_usd <= 0.0:
            ap.error(f"--max-budget-usd must be finite and > 0, got {args.max_budget_usd}")
        if args.hourly_rate_usd <= 0.0:
            ap.error("--max-budget-usd requires --hourly-rate-usd > 0")
    if args.stream_r2_shards:
        if not args.data_uri:
            ap.error("--stream-r2-shards requires --data-uri")
        if args.eval_every and args.data is None:
            ap.error("--eval-every > 0 requires --data containing val.bin")
    elif args.data is None:
        ap.error("--data is required unless --stream-r2-shards is set")
    return args


def _resolve_heartbeat_uri(
    r2_ckpt_uri: str | None,
    r2_heartbeat_uri: str | None,
    no_r2_heartbeat: bool,
) -> str | None:
    """Resolve the remote R2 heartbeat URI from CLI flags."""
    if no_r2_heartbeat:
        return None
    if r2_heartbeat_uri:
        return r2_heartbeat_uri
    if r2_ckpt_uri:
        return f"{r2_ckpt_uri.rstrip('/')}/heartbeat.json"
    return None


def _prune_restored_heartbeat(
    resume_root: Path | str,
    r2_ckpt_uri: str,
    resolved_hb_uri: str | None,
) -> None:
    """Remove any restored heartbeat file from `resume_root` so later syncs cannot clobber live heartbeats."""
    root_path = Path(resume_root).resolve()
    candidates: list[Path] = [root_path / "heartbeat.json"]
    prefix = r2_ckpt_uri.rstrip("/") + "/"
    if resolved_hb_uri and resolved_hb_uri.startswith(prefix):
        rel = resolved_hb_uri[len(prefix):].lstrip("/")
        if rel:
            custom = (root_path / rel).resolve()
            try:
                custom.relative_to(root_path)
            except ValueError:
                custom = None
            if custom is not None and custom != root_path:
                candidates.append(custom)
    for path in candidates:
        if path.is_file() or path.is_symlink():
            path.unlink(missing_ok=True)


def _resolve_train_data_path(data_dir: Path) -> Path:
    """Resolve either monolithic `<data>/train.bin` or sharded `<data>` directory."""
    monolithic = data_dir / "train.bin"
    if monolithic.is_file():
        return monolithic
    return data_dir


def _build_train_loader_factory(
    args: argparse.Namespace,
    out: Path,
    *,
    rank: int,
    dp_rank: int,
    dp_size: int,
    created_loaders: list | None = None,
):
    """Build the `(seq_len, batch_size) -> loader` factory for local or R2-streamed shards."""
    if args.stream_r2_shards:
        from src.data.r2_shard_stream import R2ShardStreamLoader

        cache_base = args.r2_cache_dir if args.r2_cache_dir is not None else Path("/tmp/gorgon-cache")
        shared_cache = bool(getattr(args, "r2_cache_shared", False))
        prefetch_workers = int(getattr(args, "r2_prefetch_workers", 2))
        rank_cache = (cache_base / "shared") if shared_cache else (cache_base / f"rank_{rank}")

        def _stream_factory(seq_len: int, batch_size: int) -> R2ShardStreamLoader:
            loader = R2ShardStreamLoader(
                data_uri=args.data_uri,
                seq_len=seq_len,
                batch_size=batch_size,
                cache_dir=rank_cache,
                max_cache_shards=args.r2_cache_max_shards,
                verify_checksums=args.verify_manifest,
                shuffle=True,
                seed=args.seed,
                dp_rank=dp_rank,
                dp_size=dp_size,
                prefetch_workers=prefetch_workers,
                shared_cache=shared_cache,
            )
            if created_loaders is not None:
                created_loaders.append(loader)
            return loader

        return _stream_factory

    from src.data.compile_cache import (
        build_compile_cache_key,
        restore_compile_cache_from_r2,
        upload_compile_cache_to_r2,
    )
    from src.data.loader import PackedLoader

    train_path = _resolve_train_data_path(args.data)

    def _packed_factory(seq_len: int, batch_size: int) -> PackedLoader:
        loader = PackedLoader(
            train_path, seq_len, batch_size,
            shuffle=True, seed=args.seed,
            dp_rank=dp_rank, dp_size=dp_size,
        )
        if created_loaders is not None:
            created_loaders.append(loader)
        return loader

    return _packed_factory


def _adapt_shared_data_state_for_dp_rank(
    data_state: dict | None,
    *,
    dp_rank: int,
    dp_size: int,
    train_loader,
    curriculum=None,
    loader_factory=None,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    global_tokens_per_step: int | None = None,
) -> dict | None:
    """Adapt rank-0's shared `data_state` for a local `dp_rank` and optional host topology change.

    `save_resume_dcp` writes a single shared `dcp_meta.json` from rank 0 (`dp_rank=0`).
    On multi-DP resume (`dp_size > 1`) or host topology change (`dp_size`, `batch_size`,
    `grad_accum`), adapts the shared stream counters and `shard_cursor` cleanly while
    preserving `global_tokens_per_step` with zero duplicated or skipped tokens.
    """
    if not isinstance(data_state, dict):
        return data_state

    cursor = data_state.get("shard_cursor")
    fp = data_state.get("fingerprint") if isinstance(data_state.get("fingerprint"), dict) else {}
    saved_dp_size = cursor.get("dp_size") if isinstance(cursor, dict) else fp.get("dp_size")
    saved_grad_accum = fp.get("grad_accum")
    saved_stages = fp.get("stage_shapes") or fp.get("stages") or data_state.get("stages_at_save")
    saved_batch_size = None
    if isinstance(saved_stages, list) and saved_stages:
        raw_sidx = int(data_state.get("stage_idx", 0))
        if 0 <= raw_sidx < len(saved_stages) and len(saved_stages[raw_sidx]) >= 2:
            saved_batch_size = int(saved_stages[raw_sidx][1])

    world_size_changed = (
        isinstance(saved_dp_size, int)
        and not isinstance(saved_dp_size, bool)
        and saved_dp_size != dp_size
    )
    bs_ga_changed = (
        (batch_size is not None and saved_batch_size is not None and int(batch_size) != saved_batch_size)
        or (grad_accum is not None and isinstance(saved_grad_accum, int) and int(grad_accum) != saved_grad_accum)
    )
    if not world_size_changed and not bs_ga_changed and (dp_size <= 1 or dp_rank <= 0):
        return data_state

    target_loader = train_loader
    created_temp_loader = False
    if curriculum is not None and loader_factory is not None:
        raw_stage = data_state.get("stage_idx")
        if isinstance(raw_stage, int) and not isinstance(raw_stage, bool):
            if 0 <= raw_stage < len(curriculum.stages):
                st = curriculum.stages[raw_stage]
                if (
                    getattr(train_loader, "seq_len", None) != st.seq_len
                    or getattr(train_loader, "batch_size", None) != st.batch_size
                ):
                    target_loader = loader_factory(st.seq_len, st.batch_size)
                    created_temp_loader = True

    try:
        if bs_ga_changed or (world_size_changed and batch_size is not None and grad_accum is not None):
            from src.train.stream import adapt_state_dict_for_host

            eff_bs = int(batch_size) if batch_size is not None else int(getattr(target_loader, "batch_size", saved_batch_size or 1))
            eff_ga = int(grad_accum) if grad_accum is not None else int(saved_grad_accum or 1)
            return adapt_state_dict_for_host(
                data_state,
                new_batch_size=eff_bs,
                new_grad_accum=eff_ga,
                new_dp_size=dp_size,
                loader=target_loader,
                old_dp_size=saved_dp_size if isinstance(saved_dp_size, int) else None,
                global_tokens_per_step=global_tokens_per_step,
            )

        if not isinstance(cursor, dict):
            return data_state

        if world_size_changed:
            adapt_fn = getattr(target_loader, "adapt_cursor_for_world_size", None)
        else:
            adapt_fn = getattr(target_loader, "adapt_cursor_for_rank", None)
        if not callable(adapt_fn):
            return data_state

        adapted_state = dict(data_state)
        adapted_state["shard_cursor"] = adapt_fn(cursor)
        return adapted_state
    finally:
        if created_temp_loader and hasattr(target_loader, "close"):
            target_loader.close()


def _read_saved_global_tokens_per_step(resume_root: Path | str) -> int | None:
    """Inspect restored `commit_manifest.json` or `dcp_meta.json` for a pinned `global_tokens_per_step`."""
    root = Path(resume_root)
    candidates: list[Path] = []
    commit_latest = root / "COMMIT_LATEST"
    if commit_latest.is_file():
        cid = commit_latest.read_text(encoding="utf-8").strip()
        if cid and "/" not in cid and "\\" not in cid and cid not in (".", ".."):
            candidates.append(root / cid / "commit_manifest.json")
            candidates.append(root / cid / "dcp_meta.json")
    dcp_latest = root / "DCP_LATEST"
    if dcp_latest.is_file():
        slot = dcp_latest.read_text(encoding="utf-8").strip()
        if slot in ("dcp-slot-a", "dcp-slot-b"):
            candidates.append(root / slot / "dcp_meta.json")
    candidates.append(root / "dcp_meta.json")

    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            val = data.get("global_tokens_per_step")
            if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                return val
    return None


def _run_primary_collective(
    fn,
    *,
    is_primary_fn,
    dist_flag_any_fn,
    context: str,
):
    """Execute `fn` on rank 0 and propagate any failure across all ranks via `dist_flag_any_fn`."""
    err: BaseException | None = None
    result_val = None
    if is_primary_fn():
        try:
            result_val = fn()
        except BaseException as exc:  # noqa: BLE001
            err = exc
    if dist_flag_any_fn(err is not None):
        if err is not None:
            raise err
        raise RuntimeError(f"Rank 0 failed during {context}")
    return result_val


def _resolve_batch_and_curriculum(
    *,
    curriculum_spec: str | None,
    base_seq_len: int,
    batch_size: int,
    grad_accum: int,
    dp_size: int,
    pinned_gtps: int | None,
    total_tokens: int | None,
    total_steps: int | None,
):
    """Resolve `(eff_batch_size, eff_grad_accum, curriculum, total_steps, global_tokens_per_step)`.

    When `pinned_gtps` is set, derives `(eff_batch_size, eff_grad_accum)` via
    `derive_host_batch_config()` before building any curriculum and fails fast if
    stage 0's `tokens_per_step * dp_size` disagrees with `pinned_gtps`.
    """
    from src.train.curriculum import build_curriculum
    from src.train.stream import derive_host_batch_config

    eff_batch_size = int(batch_size)
    eff_grad_accum = int(grad_accum)
    if pinned_gtps is not None:
        eff_batch_size, eff_grad_accum = derive_host_batch_config(
            int(pinned_gtps),
            seq_len=int(base_seq_len),
            dp_size=int(dp_size),
            preferred_batch_size=int(batch_size),
        )

    curriculum = None
    if curriculum_spec:
        per_dp_tokens = (
            max(1, int(total_tokens) // int(dp_size))
            if total_tokens is not None else None
        )
        curriculum = build_curriculum(
            curriculum_spec,
            base_seq_len=int(base_seq_len),
            base_batch_size=eff_batch_size,
            grad_accum=eff_grad_accum,
            total_tokens=per_dp_tokens,
            total_steps=total_steps,
        )
        stage0_gtps = int(curriculum.stages[0].tokens_per_step(eff_grad_accum)) * int(dp_size)
        if pinned_gtps is not None and stage0_gtps != int(pinned_gtps):
            raise ValueError(
                f"--curriculum stage 0 tokens_per_step * dp_size ({stage0_gtps}) "
                f"disagrees with pinned global_tokens_per_step ({pinned_gtps})"
            )
        resolved_total_steps = int(curriculum.total_steps)
        global_tokens_per_step = int(pinned_gtps) if pinned_gtps is not None else stage0_gtps
    else:
        global_tokens_per_step = (
            int(pinned_gtps)
            if pinned_gtps is not None
            else eff_batch_size * int(base_seq_len) * eff_grad_accum * int(dp_size)
        )
        resolved_total_steps = (
            int(total_steps)
            if total_steps is not None
            else max(1, int(total_tokens) // global_tokens_per_step)
        )

    return (
        eff_batch_size,
        eff_grad_accum,
        curriculum,
        resolved_total_steps,
        global_tokens_per_step,
    )


def _wrap_profiled_train_step(
    base_train_step,
    *,
    profile_steps: int,
    total_steps: int,
    out_dir: Path,
    export_trace: bool = False,
):
    """Wrap rank-0 `train_step` to capture `profile_steps` steps via `torch.profiler`."""
    import torch

    warmup_calls = 0 if total_steps <= 1 else 1
    active_calls = max(1, min(int(profile_steps), max(1, total_steps - warmup_calls)))
    state = {"calls": 0, "prof": None, "done": False}
    use_cuda = torch.cuda.is_available()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if use_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def _finalize() -> None:
        if state["prof"] is not None:
            prof = state["prof"]
            state["prof"] = None
            state["done"] = True
            prof.__exit__(None, None, None)
            captured = max(1, state["calls"] - warmup_calls)
            sort_key = "cuda_time_total" if use_cuda else "cpu_time_total"
            print(
                f"[profiler] captured {captured} step(s) (warmup={warmup_calls}):\n"
                + prof.key_averages().table(sort_by=sort_key, row_limit=25)
            )
            if export_trace:
                out_dir.mkdir(parents=True, exist_ok=True)
                trace_path = out_dir / "profiler_trace.json"
                prof.export_chrome_trace(str(trace_path))
                print(f"[profiler] wrote Chrome trace -> {trace_path}")

    def _wrapped(model, micro_batches, lr):
        idx = state["calls"]
        state["calls"] = idx + 1
        if state["done"] or idx < warmup_calls:
            return base_train_step(model, micro_batches, lr)
        if state["prof"] is None:
            prof = torch.profiler.profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
            )
            prof.__enter__()
            state["prof"] = prof
        try:
            out = base_train_step(model, micro_batches, lr)
        except BaseException as exc:
            if state["prof"] is not None:
                prof = state["prof"]
                state["prof"] = None
                state["done"] = True
                prof.__exit__(type(exc), exc, exc.__traceback__)
            raise
        if idx + 1 >= warmup_calls + active_calls:
            _finalize()
        return out

    _wrapped.close = _finalize
    return _wrapped


def main() -> None:
    args = _parse_args()

    import torch
    import torch.distributed as dist

    from src.model.blocks import load_config
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_muon import HybridOptimizer, Muon
    from src.model.cuda_train_step import make_train_step
    from src.model.cuda_distributed import (
        AsyncDCPCheckpointer,
        init_distributed, shutdown, barrier, is_primary, get_rank, get_world_size,
        build_mesh, wrap_backbone, apply_fp8_training, ep_group, make_load_reduce_fn,
        gather_portable_state_dict, save_resume_dcp, load_resume_dcp, has_resume_dcp,
    )
    from src.data.compile_cache import (
        build_compile_cache_key,
        restore_compile_cache_from_r2,
        upload_compile_cache_to_r2,
    )
    from src.data.loader import PackedLoader
    from src.data.r2_sync import (
        BackgroundCheckpointSync,
        download_dir_if_exists,
        format_commit_id,
        prune_local_commits,
        publish_immutable_commit,
        restore_verified_commit,
        verify_shard_manifest,
    )
    from src.ops.fleet import LeaseRecord, R2FencingLease
    from src.train.parallel import ParallelConfig
    from src.train.moe_balance import attach_balancer, balancer_for_config
    from src.train.replay import build_replay_loader_factory
    from src.train.stream import build_data_cursor
    from src.train.loop import TrainConfig, train
    from src.train.logging import create_logger, restore_trackio_db_from_snapshot
    from src.train.checkpoint import (
        CheckpointStore,
        check_weight_keys,
        load_weights_dict,
        save_weights,
    )
    from src.train.preemption import PreemptionGuard

    init_distributed()
    rank, world_size = get_rank(), get_world_size()
    bg_sync: BackgroundCheckpointSync | None = None
    dcp_saver: AsyncDCPCheckpointer | None = None
    stop_guard: PreemptionGuard | None = None
    lease_mgr: R2FencingLease | None = None
    active_lease: LeaseRecord | None = None
    fencing_token: int = 1
    logger = None
    final_step: int | None = None
    final_tokens_seen: int = 0
    last_final_committed_step: int | None = None
    stopped_early: bool = False
    created_loaders: list = []
    had_error = False
    compile_cache_key: str | None = None

    def _dist_flag_any(local_flag: bool) -> bool:
        if world_size <= 1 or not dist.is_initialized():
            return local_flag
        reduce_dev = "cuda" if dist.get_backend() == "nccl" else "cpu"
        flag = torch.tensor([1 if local_flag else 0], dtype=torch.int32, device=reduce_dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(int(flag.item()) > 0)

    try:
        cfg = load_config(str(args.config))
        if args.grad_checkpoint_mode is not None:
            cfg.grad_checkpoint_mode = args.grad_checkpoint_mode
            cfg.grad_checkpoint = (args.grad_checkpoint_mode != "none")
        if args.grad_checkpoint_layers is not None:
            cfg.grad_checkpoint_layers = args.grad_checkpoint_layers
            cfg.validate()
        if args.moe_fused_3d:
            cfg.moe_fused_3d = True
        if args.fp8:
            cfg.fp8_training = True
            cfg.validate()
        if args.chunk_size is not None:
            cfg.chunk_size = args.chunk_size
        if args.compile_mode is not None:
            cfg.torch_compile_mode = args.compile_mode

        if args.r2_compile_cache_uri:
            gpu_arch = "cpu"
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                gpu_arch = f"sm_{major}{minor}"
            try:
                import triton as _triton  # noqa: PLC0415
                triton_ver = getattr(_triton, "__version__", "unknown")
            except ImportError:
                triton_ver = "none"
            compile_cache_key = build_compile_cache_key(
                gpu_arch=gpu_arch,
                torch_version=getattr(torch, "__version__", "unknown"),
                triton_version=triton_ver,
                config_payload=dataclasses.asdict(cfg),
            )
            if is_primary():
                res = restore_compile_cache_from_r2(args.r2_compile_cache_uri, compile_cache_key)
                print(
                    f"[compile-cache] key={compile_cache_key} "
                    f"restored={res['restored']} files={res['restored_files']}"
                )
            barrier()
        if args.ep_decoupled_dp and args.ep_size > 1:
            raise ValueError(
                "--ep-decoupled-dp with --ep-size > 1 requires full 2D DeviceMesh dense/MoE "
                "wrap_backbone sharding (gated on #619 live Hopper --profile-steps 5 trace); "
                "use --ep-size 1 for single-node 5.11B runs."
            )
        pcfg = ParallelConfig(world_size=world_size, ep_size=args.ep_size,
                              n_experts=cfg.n_experts if cfg.n_moe_layers else None,
                              decoupled_dp=args.ep_decoupled_dp)
        dp_rank = pcfg.dense_dp_rank(rank)

        out = args.out
        if is_primary():
            out.mkdir(parents=True, exist_ok=True)
            if not args.stream_r2_shards:
                if args.data_uri and (not args.data.exists() or not any(args.data.iterdir())):
                    got = download_dir_if_exists(args.data_uri, args.data)
                    print(f"[data] bootstrapped {len(got)} file(s) from {args.data_uri} -> {args.data}")
                if args.verify_manifest:
                    summary = verify_shard_manifest(args.data)
                    print(
                        f"[data] verified {summary['n_shards']} shard(s), "
                        f"{summary['total_tokens']:,} tokens, "
                        f"{summary['verified_checksums']} sha256 checksum(s)"
                    )
            else:
                print(
                    f"[data] streaming R2 shards from {args.data_uri} "
                    f"(max_cache_shards={args.r2_cache_max_shards}, "
                    f"verify_checksums={args.verify_manifest})"
                )
        barrier()

        resolved_hb_uri = (
            _resolve_heartbeat_uri(args.r2_ckpt_uri, args.r2_heartbeat_uri, args.no_r2_heartbeat)
            if is_primary() else None
        )
        use_immutable_r2 = bool(
            args.r2_ckpt_uri
            and (args.immutable_r2_commits if args.immutable_r2_commits is not None else True)
        )
        resume_root = str(args.resume) if args.resume is not None else str(out / "resume")
        if use_immutable_r2:
            def _acquire_lease() -> int:
                nonlocal lease_mgr, active_lease
                owner_id = args.r2_owner_id or f"run-{uuid.uuid4().hex[:12]}"
                host_id = args.r2_host_id or socket.gethostname()
                lease_mgr = R2FencingLease(args.r2_ckpt_uri)
                active_lease = lease_mgr.acquire(
                    owner_id=owner_id,
                    host_id=host_id,
                    ttl_seconds=args.r2_lease_ttl_seconds,
                )
                tok = int(active_lease.fencing_token)
                print(
                    f"[lease] acquired single-writer lease at {lease_mgr.lease_uri} "
                    f"(owner={owner_id}, host={host_id}, fencing_token={tok})"
                )
                return tok

            acquired_tok = _run_primary_collective(
                _acquire_lease,
                is_primary_fn=is_primary,
                dist_flag_any_fn=_dist_flag_any,
                context="R2 fencing lease acquire",
            )
            if is_primary():
                fencing_token = int(acquired_tok)
            if world_size > 1 and dist.is_initialized():
                tok_box = [fencing_token]
                dist.broadcast_object_list(tok_box, src=0)
                fencing_token = int(tok_box[0])

        if args.r2_ckpt_uri:
            def _restore_from_r2() -> None:
                restored_commit = (
                    restore_verified_commit(args.r2_ckpt_uri, resume_root)
                    if use_immutable_r2
                    else None
                )
                if restored_commit is not None:
                    print(
                        f"[resume] verified immutable commit {restored_commit['commit_id']} "
                        f"(from_cache={restored_commit['from_cache']}, "
                        f"fallback={restored_commit['fallback']}) -> {resume_root}"
                    )
                elif not has_resume_dcp(resume_root):
                    restored = download_dir_if_exists(args.r2_ckpt_uri, resume_root)
                    if restored:
                        _prune_restored_heartbeat(resume_root, args.r2_ckpt_uri, resolved_hb_uri)
                        print(f"[resume] pulled {len(restored)} file(s) from {args.r2_ckpt_uri} -> {resume_root}")

            _run_primary_collective(
                _restore_from_r2,
                is_primary_fn=is_primary,
                dist_flag_any_fn=_dist_flag_any,
                context="R2 checkpoint restore",
            )
        barrier()

        torch.manual_seed(args.seed)   # identical seed on every rank: same init pre-shard
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cpu"
        model = CUDAMambaModel(cfg, device=device, ep_size=pcfg.ep_size, ep_rank=rank % pcfg.ep_size)

        resuming = has_resume_dcp(resume_root)
        if args.init is not None:
            if resuming:
                if is_primary():
                    print(f"[init] ignoring --init {args.init}: active resume bundle at {resume_root}")
            else:
                init_sd = load_weights_dict(str(args.init))
                local_expected = model._portable_state_dict()
                if pcfg.ep_size > 1:
                    init_sd = {k: v for k, v in init_sd.items()
                               if k in local_expected or k.startswith("moe_route_bias.")}
                check_weight_keys(init_sd, local_expected, where=f"--init:{args.init}")
                model._load_portable(init_sd)
                if is_primary():
                    print(f"[init] loaded portable base weights from {args.init}")

        mesh = build_mesh(dp_size=pcfg.dp_size, ep_size=pcfg.ep_size)
        if getattr(cfg, "fp8_training", False):
            n_fp8 = apply_fp8_training(model, enable_fsdp_all_gather=(args.dp_mode == "fsdp2"))
            if is_primary():
                print(f"[fp8] converted {n_fp8} dense nn.Linear layers via torchao")
        wrap_backbone(
            model,
            mesh["dp"],
            reshard_after_forward=args.reshard_after_forward,
            dp_mode=args.dp_mode,
            reduce_dtype=args.fsdp_reduce_dtype,
        )
        if pcfg.ep_size > 1:
            model.set_ep_group(ep_group(mesh))

        base_lr = args.base_lr

        from torch.distributed.tensor import DTensor

        def _split_dtensor_groups(params_list, extra_opts):
            dt_params = [p for p in params_list if isinstance(p, DTensor)]
            plain_params = [p for p in params_list if not isinstance(p, DTensor)]
            out_groups = []
            if dt_params:
                out_groups.append({"params": dt_params, **extra_opts})
            if plain_params:
                out_groups.append({"params": plain_params, **extra_opts})
            return out_groups

        def _adamw_groups(named_params):
            regular, engram_params = [], []
            for name, p in named_params:
                if name.startswith("engram_blocks."):
                    engram_params.append(p)
                else:
                    regular.append(p)
            groups = []
            if regular:
                groups.extend(_split_dtensor_groups(regular, {"lr": base_lr}))
            if engram_params:
                lr_scale = float(getattr(cfg, "engram_lr_scale", 5.0))
                groups.extend(
                    _split_dtensor_groups(
                        engram_params,
                        {
                            "lr": base_lr * lr_scale,
                            "weight_decay": 0.0,
                            "engram_lr_scale": lr_scale,
                        },
                    )
                )
            return groups

        def _make_adamw(groups, lr: float):
            import inspect as _inspect
            kw = {"lr": lr}
            if torch.cuda.is_available() and "fused" in _inspect.signature(torch.optim.AdamW).parameters:
                kw["fused"] = True
            return torch.optim.AdamW(groups, **kw)

        if cfg.optimizer == "muon":
            from src.model.blocks import is_muon_param
            muon_params, adam_named = [], []
            for name, p in model.named_parameters():
                if is_muon_param(name, p.ndim):
                    muon_params.append(p)
                else:
                    adam_named.append((name, p))
            muon_lr = cfg.muon_lr if cfg.muon_lr is not None else base_lr
            adam = _make_adamw(_adamw_groups(adam_named), base_lr) if adam_named else None
            muon_dp_group = mesh["dp"].get_group() if (args.dp_mode == "ddp" and pcfg.dp_size > 1) else None
            muon = (Muon(muon_params, lr=base_lr, lr_scale=muon_lr / base_lr,
                         momentum=cfg.muon_momentum, ns_steps=cfg.muon_ns_steps,
                         weight_decay=cfg.muon_weight_decay,
                         rms_scale=cfg.muon_rms_scale,
                         bf16_ns=(cfg.precision == "bf16" and torch.cuda.is_available()),
                         dp_group=muon_dp_group)
                   if muon_params else None)
            opt = HybridOptimizer(adam, muon)
        else:
            opt = _make_adamw(_adamw_groups(model.named_parameters()), base_lr)

        balancer = balancer_for_config(cfg)
        load_reduce = make_load_reduce_fn() if world_size > 1 else None
        train_step = make_train_step(model, opt, grad_clip=args.grad_clip,
                                     balancer=balancer, load_reduce=load_reduce,
                                     ep_group=(ep_group(mesh) if pcfg.ep_size > 1 else None))

        loader_factory = _build_train_loader_factory(
            args,
            out,
            rank=rank,
            dp_rank=dp_rank,
            dp_size=pcfg.dp_size,
            created_loaders=created_loaders,
        )

        saved_gtps = _read_saved_global_tokens_per_step(resume_root) if resuming else None
        if (
            args.global_tokens_per_step is not None
            and saved_gtps is not None
            and int(args.global_tokens_per_step) != int(saved_gtps)
        ):
            raise ValueError(
                f"--global-tokens-per-step={args.global_tokens_per_step} disagrees with "
                f"checkpoint pinned global_tokens_per_step={saved_gtps}"
            )
        pinned_gtps: int | None = args.global_tokens_per_step or saved_gtps

        (
            eff_batch_size,
            eff_grad_accum,
            curriculum,
            total_steps,
            global_tokens_per_step,
        ) = _resolve_batch_and_curriculum(
            curriculum_spec=args.curriculum,
            base_seq_len=cfg.seq_len,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            dp_size=pcfg.dp_size,
            pinned_gtps=pinned_gtps,
            total_tokens=args.total_tokens,
            total_steps=args.total_steps,
        )
        if pinned_gtps is not None and is_primary() and (
            eff_batch_size != args.batch_size or eff_grad_accum != args.grad_accum
        ):
            print(
                f"[resume] derived host batch config for dp_size={pcfg.dp_size}: "
                f"batch_size={eff_batch_size}, grad_accum={eff_grad_accum} "
                f"(pinned global_tokens_per_step={global_tokens_per_step})"
            )
        if curriculum is not None:
            train_loader = loader_factory(curriculum.stages[0].seq_len, curriculum.stages[0].batch_size)
        else:
            train_loader = loader_factory(cfg.seq_len, eff_batch_size)

        replay_loader_factory = None
        if args.replay_data_dir is not None:
            replay_loader_factory = build_replay_loader_factory(
                args.replay_data_dir,
                seed=args.seed,
                dp_rank=dp_rank,
                dp_size=pcfg.dp_size,
            )

        val_eval = None
        if args.eval_every:
            from src.eval.val_loss import evaluate
            val_loader = PackedLoader(args.data / "val.bin", cfg.seq_len, eff_batch_size,
                                      shuffle=False, drop_last=False)
            np_to = lambda a: a.detach().to("cpu").numpy()   # noqa: E731
            val_eval = lambda m: evaluate(m, val_loader, to_numpy=np_to)   # noqa: E731

        warmup = args.warmup_steps if args.warmup_steps is not None else max(1, total_steps // 100)
        store = CheckpointStore(resume_root)

        start_step = 0
        start_data_state = None
        if resuming:
            meta = load_resume_dcp(model, opt, resume_root, ep_size=pcfg.ep_size)
            start_step = int(meta["step"])
            start_data_state = meta.get("data_state")
            if start_data_state is not None and not args.ignore_data_state:
                start_data_state = _adapt_shared_data_state_for_dp_rank(
                    start_data_state,
                    dp_rank=dp_rank,
                    dp_size=pcfg.dp_size,
                    train_loader=train_loader,
                    curriculum=curriculum,
                    loader_factory=loader_factory,
                    batch_size=eff_batch_size,
                    grad_accum=eff_grad_accum,
                    global_tokens_per_step=global_tokens_per_step,
                )
            if is_primary():
                print(f"[resume] from step {start_step} (world_size={world_size}, "
                     f"ep_size={pcfg.ep_size})")
        attach_balancer(balancer, model)

        if is_primary() and args.r2_ckpt_uri:
            bg_sync = BackgroundCheckpointSync(
                args.r2_ckpt_uri,
                max_retries=args.r2_sync_retries,
                retry_backoff_seconds=args.r2_sync_backoff,
            )

        if is_primary() and args.tracker == "trackio" and start_step > 0:
            target_trackio_db = (
                args.trackio_db
                if args.trackio_db is not None
                else (out / "trackio_metrics.sqlite")
            )
            if restore_trackio_db_from_snapshot(
                Path(resume_root) / "metrics_snapshot", target_trackio_db
            ):
                print(f"[resume] restored Trackio metrics DB -> {target_trackio_db}")

        logger = create_logger(
            out,
            backend=args.tracker,
            rank=rank,
            append=(start_step > 0),
            project=args.trackio_project,
            run_name=args.trackio_run_name,
            db_path=args.trackio_db,
            config={
                "config": str(args.config),
                "world_size": world_size,
                "ep_size": pcfg.ep_size,
                "dp_mode": args.dp_mode,
                "seed": args.seed,
            },
        )

        if args.async_dcp or args.dcp_double_buffer or use_immutable_r2:
            dcp_saver = AsyncDCPCheckpointer(
                async_save=args.async_dcp,
                double_buffer=(args.dcp_double_buffer and not use_immutable_r2),
            )

        def on_checkpoint(
            step: int,
            data_state=None,
            *,
            export_portable: bool | None = None,
            is_final: bool = False,
        ) -> None:
            nonlocal active_lease, last_final_committed_step
            sync_err: BaseException | None = None
            if bg_sync is not None:
                # Wait for any in-flight R2 upload before mutating resume_root (portable weights + DCP).
                try:
                    bg_sync.wait_idle()
                except BaseException as exc:  # noqa: BLE001
                    sync_err = exc
            if _dist_flag_any(sync_err is not None):
                if sync_err is not None:
                    raise sync_err
                raise RuntimeError("Rank 0 background checkpoint sync failed before checkpointing")
            barrier()
            is_emergency = bool(stop_guard is not None and stop_guard.should_stop())
            effective_is_final = bool(is_final or (not is_emergency and int(step) == int(total_steps)))
            if effective_is_final:
                do_portable = True
            else:
                do_portable = (not args.skip_intermediate_portable) if export_portable is None else export_portable
            tokens_at_step = (
                curriculum.tokens_before(step) * pcfg.dp_size
                if curriculum is not None
                else int(step) * int(global_tokens_per_step)
            )
            extra_meta = {
                "data_state": data_state,
                "global_tokens_per_step": int(global_tokens_per_step),
                "tokens_seen": int(tokens_at_step),
                "fencing_token": int(fencing_token),
            }

            if use_immutable_r2:
                assert dcp_saver is not None
                commit_id = format_commit_id(int(step), int(fencing_token))
                commit_path = Path(resume_root) / commit_id
                cursor_payload = build_data_cursor(
                    data_state,
                    global_step=int(step),
                    tokens_seen=int(tokens_at_step),
                    global_tokens_per_step=int(global_tokens_per_step),
                    batch_size=eff_batch_size,
                )

                def _publish_commit_on_primary() -> None:
                    def _primary_publish() -> None:
                        nonlocal active_lease
                        if hasattr(logger, "snapshot_metrics"):
                            logger.snapshot_metrics(Path(resume_root) / "metrics_snapshot")
                        if lease_mgr is not None and active_lease is not None:
                            active_lease = lease_mgr.renew(
                                active_lease,
                                ttl_seconds=args.r2_lease_ttl_seconds,
                            )
                        cur_lease = active_lease
                        tag_to_apply = (
                            args.r2_milestone_tag
                            if (effective_is_final and args.r2_milestone_tag)
                            else None
                        )

                        def _do_publish() -> None:
                            publish_immutable_commit(
                                commit_path,
                                args.r2_ckpt_uri,
                                step=int(step),
                                fencing_token=int(fencing_token),
                                tokens_seen=int(tokens_at_step),
                                global_tokens_per_step=int(global_tokens_per_step),
                                data_cursor=cursor_payload,
                                verify_fencing_fn=(
                                    (lambda: lease_mgr.verify(cur_lease.owner_id, cur_lease.fencing_token))
                                    if (lease_mgr is not None and cur_lease is not None)
                                    else None
                                ),
                                retain_commits=args.r2_retain_commits,
                                milestone_tag=tag_to_apply,
                            )
                            prune_local_commits(
                                resume_root,
                                retain=args.r2_retain_commits,
                                keep_commit_id=commit_id,
                            )

                        if bg_sync is not None and not is_emergency:
                            bg_sync.submit_commit(_do_publish)
                        else:
                            _do_publish()

                    _run_primary_collective(
                        _primary_publish,
                        is_primary_fn=is_primary,
                        dist_flag_any_fn=_dist_flag_any,
                        context=f"immutable commit publication ({commit_id})",
                    )
                    if stop_guard is not None:
                        stop_guard.mark_lease_renewed()

                if do_portable:
                    # Synchronous DCP + portable weights inside commit_path before manifest hashing.
                    dcp_saver.save(
                        model, opt, resume_root, step=step, world_size=world_size,
                        ep_size=pcfg.ep_size, extra=extra_meta,
                        commit_dir=commit_id, emergency=is_emergency,
                    )
                    dcp_saver.wait()
                    sd = gather_portable_state_dict(model, ep_process_group=(
                        ep_group(mesh) if pcfg.ep_size > 1 else None))
                    _run_primary_collective(
                        lambda: save_weights(sd, str(commit_path / "weights.safetensors"), config=cfg),
                        is_primary_fn=is_primary,
                        dist_flag_any_fn=_dist_flag_any,
                        context=f"portable weights export ({commit_id})",
                    )
                    barrier()
                    _publish_commit_on_primary()
                else:
                    dcp_saver.save(
                        model, opt, resume_root, step=step, world_size=world_size,
                        ep_size=pcfg.ep_size, extra=extra_meta,
                        commit_dir=commit_id, emergency=is_emergency,
                        on_committed=_publish_commit_on_primary,
                    )
                if effective_is_final:
                    last_final_committed_step = int(step)
                return

            if dcp_saver is not None:
                def _post_dcp_commit() -> None:
                    if not do_portable and is_primary():
                        latest_path = Path(resume_root) / "LATEST"
                        latest_text = latest_path.read_text(encoding="utf-8").strip() if latest_path.is_file() else "dcp"
                        latest_path.write_text(f"{latest_text}\n", encoding="utf-8")
                    if is_primary() and hasattr(logger, "snapshot_metrics"):
                        logger.snapshot_metrics(Path(resume_root) / "metrics_snapshot")
                    if bg_sync is not None:
                        bg_sync.submit(resume_root)

                dcp_saver.save(
                    model, opt, resume_root, step=step, world_size=world_size,
                    ep_size=pcfg.ep_size, extra=extra_meta,
                    emergency=is_emergency,
                    on_committed=_post_dcp_commit,
                )
            else:
                save_resume_dcp(
                    model, opt, resume_root, step=step, world_size=world_size,
                    ep_size=pcfg.ep_size, extra=extra_meta,
                )
            if do_portable:
                sd = gather_portable_state_dict(model, ep_process_group=(
                    ep_group(mesh) if pcfg.ep_size > 1 else None))
                store.save(
                    step=step, loss_scale_state=None,
                    weights_serializer=lambda p: save_weights(sd, p, config=cfg),
                    optimizer_serializer=lambda p: None,   # optimizer state lives in DCP above
                    data_state=data_state,
                    is_primary=is_primary(), barrier=barrier, rank=rank,
                )
            elif dcp_saver is None and is_primary():
                # Keep an updated LATEST marker for atomic R2 sync even when skipping portable export.
                latest_path = Path(resume_root) / "LATEST"
                latest_text = latest_path.read_text(encoding="utf-8").strip() if latest_path.is_file() else "dcp"
                latest_path.write_text(f"{latest_text}\n", encoding="utf-8")
            if dcp_saver is None:
                if is_primary() and hasattr(logger, "snapshot_metrics"):
                    logger.snapshot_metrics(Path(resume_root) / "metrics_snapshot")
                if bg_sync is not None:
                    bg_sync.submit(resume_root)
            if effective_is_final:
                last_final_committed_step = int(step)

        hb_path = (args.heartbeat_file or (out / "heartbeat.json")) if is_primary() else None
        tcfg = TrainConfig(
            total_steps=total_steps, base_lr=base_lr, warmup_steps=warmup,
            grad_accum=eff_grad_accum, grad_clip=args.grad_clip,
            log_every=args.log_every, eval_every=(args.eval_every or total_steps + 1),
            ckpt_every=args.ckpt_every, ckpt_every_minutes=args.ckpt_every_minutes,
            out_dir=str(out), seed=args.seed,
            dp_size=pcfg.dp_size,
            lr_schedule=args.lr_schedule, decay_frac=args.decay_frac,
            decay_shape=args.decay_shape,
            freeze_router_bias_at_decay=args.freeze_router_bias_at_decay,
            decay_replay_ratio=args.decay_replay_ratio,
            replay_data_dir=str(args.replay_data_dir) if args.replay_data_dir is not None else None,
        )

        if is_primary():
            print(f"[dist] world_size={world_size} dp_size={pcfg.dp_size} "
                  f"ep_size={pcfg.ep_size} dp_mode={args.dp_mode} rank={rank} total_steps={total_steps} "
                  f"schedule={args.lr_schedule}({args.decay_shape})")

        if is_primary() and args.profile_steps > 0:
            remaining_steps = max(0, total_steps - start_step)
            if remaining_steps > 0:
                train_step = _wrap_profiled_train_step(
                    train_step,
                    profile_steps=args.profile_steps,
                    total_steps=remaining_steps,
                    out_dir=out,
                    export_trace=args.profile_trace,
                )

        def _periodic_lease_renew_on_primary() -> None:
            nonlocal active_lease
            if not is_primary() or lease_mgr is None or active_lease is None:
                return
            active_lease = lease_mgr.renew(
                active_lease,
                ttl_seconds=args.r2_lease_ttl_seconds,
            )

        with PreemptionGuard(
            heartbeat_path=hb_path,
            heartbeat_uri=resolved_hb_uri,
            sync_status_fn=(bg_sync.status if bg_sync is not None else None),
            max_budget_usd=args.max_budget_usd,
            hourly_rate_usd=args.hourly_rate_usd,
            max_runtime_seconds=args.max_runtime_seconds,
            ckpt_every_minutes=args.ckpt_every_minutes,
            lease_renew_fn=(_periodic_lease_renew_on_primary if use_immutable_r2 else None),
            lease_renew_interval_seconds=(
                (float(args.r2_lease_ttl_seconds) / 3.0) if use_immutable_r2 else None
            ),
            distributed_reduce=_dist_flag_any,
        ) as guard:
            stop_guard = guard
            try:
                result = train(
                    model, train_loader, tcfg, train_step, val_eval=val_eval,
                    logger=logger, on_checkpoint=on_checkpoint, start_step=start_step,
                    curriculum=curriculum,
                    loader_factory=loader_factory if curriculum is not None else None,
                    replay_loader_factory=replay_loader_factory,
                    start_data_state=start_data_state,
                    ignore_data_state=args.ignore_data_state,
                    balancer=balancer,
                    stop_guard=guard,
                )
            finally:
                close_prof = getattr(train_step, "close", None)
                if callable(close_prof):
                    close_prof()

        final_step = int(result["step"])
        final_tokens_seen = int(result["tokens_seen"])
        stopped_early = bool(result.get("stopped_early"))
        if not stopped_early and final_step != last_final_committed_step and (
            (tcfg.ckpt_every > 0 and final_step % tcfg.ckpt_every != 0)
            or args.skip_intermediate_portable
            or args.r2_milestone_tag
        ):
            on_checkpoint(final_step, result.get("data_state"), export_portable=True, is_final=True)
        if is_primary():
            status = f"preempted({result.get('stop_reason')})" if stopped_early else "done"
            print(f"[{status}] step={final_step} tokens={final_tokens_seen} "
                  f"metrics={out / 'metrics.jsonl'}")
    except BaseException:
        had_error = True
        raise
    finally:
        for ldr in created_loaders:
            try:
                ldr.close()
            except Exception:
                pass
        try:
            drain_err: BaseException | None = None
            if dcp_saver is not None and not had_error:
                try:
                    dcp_saver.drain()
                except BaseException as exc:  # noqa: BLE001
                    drain_err = exc
            if logger is not None and hasattr(logger, "close"):
                try:
                    logger.close()
                except Exception:
                    pass
            close_err: BaseException | None = None
            if bg_sync is not None:
                try:
                    bg_sync.close(drain=not had_error, raise_on_error=not had_error)
                except BaseException as exc:  # noqa: BLE001
                    close_err = exc
            if not had_error:
                if _dist_flag_any(drain_err is not None or close_err is not None):
                    if drain_err is not None:
                        raise drain_err
                    if close_err is not None:
                        raise close_err
                    raise RuntimeError("Rank 0 final checkpoint drain or R2 sync failed")
                if is_primary() and stop_guard is not None and final_step is not None:
                    stop_guard.heartbeat(
                        step=final_step,
                        tokens_seen=final_tokens_seen,
                        status="preempted" if stopped_early else "completed",
                    )
                if is_primary() and args.r2_compile_cache_uri and compile_cache_key:
                    up_res = upload_compile_cache_to_r2(args.r2_compile_cache_uri, compile_cache_key)
                    if up_res["uploaded"]:
                        print(
                            f"[compile-cache] uploaded key={compile_cache_key} "
                            f"files={up_res['uploaded_files']}"
                        )
                if is_primary() and lease_mgr is not None and active_lease is not None:
                    try:
                        lease_mgr.release(active_lease.owner_id, active_lease.fencing_token)
                    except Exception:
                        pass
                barrier()
        finally:
            shutdown()


if __name__ == "__main__":
    main()
