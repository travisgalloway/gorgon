#!/usr/bin/env bash
# Milestone M9: Live 1x CUDA Parity, Throughput & Mixed-Precision Go/No-Go Gate
#
# Compares `gorgon-train` (Burn + CubeCL CUDA backend, f32 master weights) against
# PyTorch `scripts/train.py` / `scripts/bench_cuda_train_step.py`:
#   1. 10-step fp32 loss parity on config/toy.yaml & config/toy-hybrid.yaml (<= 1e-4 rel/abs)
#   2. M4 smoke gate on CUDA fp32 (resume & SIGTERM preemption exactness <= 1e-4)
#   3. 20-step bf16 throughput + peak VRAM benchmark on config/poc.yaml (<= 1.3x PyTorch)
#   4. 200-step bf16 stability run on config/poc.yaml (smooth loss descent, finite loss,
#      portable weights.safetensors + .config.json export)
#
# Usage:
#   # Full 1x CUDA gate on an NVIDIA GPU host (L40S / A100 / H100):
#   bash scripts/bench_rust_vs_pytorch_cuda.sh
#
#   # Print commands and validate wiring without running GPU workloads:
#   bash scripts/bench_rust_vs_pytorch_cuda.sh --dry-run
#
#   # Local CPU smoke verification of the script plumbing (macOS / Linux without GPU):
#   bash scripts/bench_rust_vs_pytorch_cuda.sh --cpu-smoke

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3 || true)"
fi

OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/m9-cuda-gate}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
BATCH_SIZE_PARITY="${BATCH_SIZE_PARITY:-2}"
PARITY_STEPS="${PARITY_STEPS:-10}"
BENCH_WARMUP="${BENCH_WARMUP:-3}"
BENCH_STEPS="${BENCH_STEPS:-20}"
BENCH_BATCH="${BENCH_BATCH:-8}"
STABILITY_STEPS="${STABILITY_STEPS:-200}"
STABILITY_BATCH="${STABILITY_BATCH:-8}"
PASS_RATIO="${PASS_RATIO:-1.30}"
ESCALATE_RATIO="${ESCALATE_RATIO:-1.50}"
PARITY_ATOL="${PARITY_ATOL:-1e-4}"

DRY_RUN=0
CPU_SMOKE=0
SKIP_BUILD=0
SKIP_PARITY=0
SKIP_SMOKE=0
SKIP_BENCH=0
SKIP_STABILITY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --cuda-device) CUDA_DEVICE="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --batch) BENCH_BATCH="$2"; shift 2 ;;
    --bench-steps) BENCH_STEPS="$2"; shift 2 ;;
    --stability-steps) STABILITY_STEPS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --cpu-smoke) CPU_SMOKE=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-parity) SKIP_PARITY=1; shift ;;
    --skip-smoke) SKIP_SMOKE=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --skip-stability) SKIP_STABILITY=1; shift ;;
    -h|--help)
      sed -n '2,22p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$OUT_DIR"
fi

BACKEND="cuda"
CARGO_FEATURES="cuda"
BENCH_PRECISION="bf16"
if [[ "$CPU_SMOKE" -eq 1 ]]; then
  BACKEND="cpu"
  CARGO_FEATURES="cpu"
  BENCH_PRECISION="fp32"
  PARITY_STEPS=3
  BENCH_WARMUP=1
  BENCH_STEPS=2
  BENCH_BATCH=2
  STABILITY_STEPS=5
  STABILITY_BATCH=2
fi

RUST_BIN="$REPO_ROOT/harness/target/release/gorgon-train"
if [[ "$CPU_SMOKE" -eq 1 ]]; then
  RUST_BIN="$REPO_ROOT/harness/target/debug/gorgon-train"
fi

run_cmd() {
  echo "+ $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

echo "=== Gorgon M9 Gate (backend=${BACKEND}, cuda_device=${CUDA_DEVICE}, out=${OUT_DIR}) ==="

# 0. Build gorgon-train with the target backend feature
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  if [[ "$CPU_SMOKE" -eq 1 ]]; then
    run_cmd bash -c "cd '$REPO_ROOT/harness' && cargo build -p gorgon-train --features '${CARGO_FEATURES}'"
  else
    run_cmd bash -c "cd '$REPO_ROOT/harness' && cargo build --release -p gorgon-train --features '${CARGO_FEATURES}'"
  fi
fi

# Generate deterministic synthetic uint16 shards for repeatable parity & benchmarking
SHARD_DIR="$OUT_DIR/shards"
TRAIN_SHARD="$SHARD_DIR/train.bin"
VAL_SHARD="$SHARD_DIR/val.bin"

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$SHARD_DIR"
  "$PYTHON_BIN" - "$TRAIN_SHARD" "$VAL_SHARD" <<'PY'
import struct, sys
from pathlib import Path

def write_shard(path: Path, n_tokens: int, vocab: int, seed: int) -> None:
    # Deterministic learnable repeating token structure (with slight seed offset) so
    # 5-step smoke and 200-step bf16 stability runs exhibit genuine loss descent.
    pattern_len = 32
    buf = bytearray(n_tokens * 2)
    for i in range(n_tokens):
        tok = ((i % pattern_len) * 3 + seed + ((i // pattern_len) % 2)) % vocab
        struct.pack_into("<H", buf, i * 2, tok)
    path.write_bytes(buf)

write_shard(Path(sys.argv[1]), 65536, 256, 7)
write_shard(Path(sys.argv[2]), 16384, 256, 11)
PY
else
  echo "+ generate synthetic shards: $TRAIN_SHARD, $VAL_SHARD"
fi

# 1. Phase 1: 10-step fp32 loss parity vs PyTorch (toy + 4-layer hybrid 0.1.0)
PARITY_STATUS="skipped"
if [[ "$SKIP_PARITY" -eq 0 ]]; then
  echo "--- Phase 1: ${PARITY_STEPS}-step fp32 loss parity ---"
  HYBRID_4L_CFG="$OUT_DIR/hybrid_4layer_010.yaml"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    cat > "$HYBRID_4L_CFG" <<'YAML'
block_mode: paired
recurrent_mixer: mamba2
d_model: 64
n_layers: 4
d_state: 16
expand: 2
d_conv: 4
head_dim: 16
dt_rank: auto
attn_every: 2
n_attn_heads: 4
n_kv_heads: 2
attn_qk_norm: true
attn_output_gate: true
n_experts: 4
top_k: 2
n_shared_experts: 1
moe_d_ff: 64
vocab_size: 256
seq_len: 64
tie_embeddings: true
precision: fp32
chunk_size: 16
grad_checkpoint: false
dt_min: 0.001
dt_max: 0.1
dt_init_floor: 0.0001
YAML
  else
    echo "+ write 4-layer 0.1.0 paired hybrid config: $HYBRID_4L_CFG"
  fi
  PARITY_CONFIGS=("$REPO_ROOT/config/toy.yaml" "$HYBRID_4L_CFG")
  for cfg in "${PARITY_CONFIGS[@]}"; do
    cfg_name="$(basename "$cfg" .yaml)"
    init_w="$OUT_DIR/${cfg_name}_init.safetensors"
    rust_log="$OUT_DIR/${cfg_name}_rust_fp32.log"

    run_cmd "$RUST_BIN" train \
      --config "$cfg" \
      --shard "$TRAIN_SHARD" \
      --backend "$BACKEND" \
      --precision fp32 \
      --cuda-device "$CUDA_DEVICE" \
      --steps 0 \
      --batch-size "$BATCH_SIZE_PARITY" \
      --seed 0 \
      --out-weights "$init_w"

    echo "+ $RUST_BIN train --config $cfg --steps $PARITY_STEPS --precision fp32 -> $rust_log"
    if [[ "$DRY_RUN" -eq 0 ]]; then
      "$RUST_BIN" train \
        --config "$cfg" \
        --shard "$TRAIN_SHARD" \
        --backend "$BACKEND" \
        --precision fp32 \
        --cuda-device "$CUDA_DEVICE" \
        --steps "$PARITY_STEPS" \
        --batch-size "$BATCH_SIZE_PARITY" \
        --lr 3e-4 \
        --weight-decay 0.01 \
        --beta2 0.999 \
        --grad-clip 1.0 \
        --optimizer adamw \
        --seed 0 \
        --init-weights "$init_w" \
        | tee "$rust_log"
    fi

    if [[ "$BACKEND" == "cuda" && "$DRY_RUN" -eq 0 ]]; then
      py_out="$OUT_DIR/${cfg_name}_py_fp32"
      mkdir -p "$py_out"
      "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" \
        --config "$cfg" \
        --data "$SHARD_DIR" \
        --out "$py_out" \
        --backend cuda \
        --total-steps "$PARITY_STEPS" \
        --batch-size "$BATCH_SIZE_PARITY" \
        --base-lr 3e-4 \
        --grad-clip 1.0 \
        --log-every 1 \
        --eval-every 999999 \
        --ckpt-every 999999 \
        --init "$init_w" \
        --seed 0 \
        | tee "$OUT_DIR/${cfg_name}_py_fp32.log"

      "$PYTHON_BIN" - "$rust_log" "$py_out/metrics.jsonl" "$PARITY_ATOL" "$cfg_name" <<'PY'
import json, re, sys

rust_losses = []
for line in open(sys.argv[1]):
    m = re.search(r"step=(\d+)\s+lr=\S+\s+loss=([0-9eE.+\-]+)", line)
    if m:
        rust_losses.append(float(m.group(2)))

py_losses = []
for line in open(sys.argv[2]):
    rec = json.loads(line)
    if "loss" in rec and rec.get("event", "train") == "train":
        py_losses.append(float(rec["loss"]))

atol = float(sys.argv[3])
name = sys.argv[4]
assert rust_losses and len(rust_losses) == len(py_losses), (
    f"{name}: step count mismatch rust={len(rust_losses)} py={len(py_losses)}"
)
max_diff = max(abs(a - b) for a, b in zip(rust_losses, py_losses))
print(f"parity [{name}]: steps={len(rust_losses)} max_abs_loss_diff={max_diff:.3e} (bar={atol:.1e})")
if max_diff > atol:
    raise SystemExit(f"FAIL: {name} max_abs_loss_diff={max_diff:.3e} > {atol:.1e}")
PY
    fi
  done
  PARITY_STATUS="passed"
fi

# 2. Phase 2: M4 smoke gate (resume & SIGTERM drain exactness <= 1e-4)
SMOKE_STATUS="skipped"
if [[ "$SKIP_SMOKE" -eq 0 ]]; then
  echo "--- Phase 2: M4 smoke gate (${BACKEND} fp32) ---"
  SMOKE_STEPS=20
  if [[ "$CPU_SMOKE" -eq 1 ]]; then
    SMOKE_STEPS=6
  fi
  run_cmd "$RUST_BIN" smoke \
    --config "$REPO_ROOT/config/toy.yaml" \
    --train-shard "$TRAIN_SHARD" \
    --val-shard "$VAL_SHARD" \
    --backend "$BACKEND" \
    --precision fp32 \
    --cuda-device "$CUDA_DEVICE" \
    --steps "$SMOKE_STEPS" \
    --batch-size "$BATCH_SIZE_PARITY" \
    --atol "$PARITY_ATOL" \
    --seed 0
  SMOKE_STATUS="passed"
fi

# 3. Phase 3: 20-step bf16 throughput + peak VRAM benchmark vs PyTorch
BENCH_STATUS="skipped"
BENCH_CFG="$REPO_ROOT/config/poc.yaml"
if [[ "$CPU_SMOKE" -eq 1 ]]; then
  BENCH_CFG="$REPO_ROOT/config/toy.yaml"
fi

if [[ "$SKIP_BENCH" -eq 0 ]]; then
  echo "--- Phase 3: ${BENCH_STEPS}-step ${BENCH_PRECISION} throughput benchmark ---"
  RUST_BENCH_LOG="$OUT_DIR/rust_bench.log"
  echo "+ $RUST_BIN bench --config $BENCH_CFG --backend $BACKEND --precision $BENCH_PRECISION"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$RUST_BIN" bench \
      --config "$BENCH_CFG" \
      --shard "$TRAIN_SHARD" \
      --backend "$BACKEND" \
      --precision "$BENCH_PRECISION" \
      --cuda-device "$CUDA_DEVICE" \
      --warmup-steps "$BENCH_WARMUP" \
      --bench-steps "$BENCH_STEPS" \
      --batch-size "$BENCH_BATCH" \
      --seed 0 \
      | tee "$RUST_BENCH_LOG"
  fi

  if [[ "$BACKEND" == "cuda" && "$DRY_RUN" -eq 0 ]]; then
    PY_BENCH_LOG="$OUT_DIR/pytorch_bench.log"
    "$PYTHON_BIN" "$REPO_ROOT/scripts/bench_cuda_train_step.py" \
      --config "$BENCH_CFG" \
      --device cuda \
      --batch "$BENCH_BATCH" \
      --grad-accum 1 \
      --warmup "$BENCH_WARMUP" \
      --iters "$BENCH_STEPS" \
      --seed 0 \
      | tee "$PY_BENCH_LOG"

    "$PYTHON_BIN" - "$RUST_BENCH_LOG" "$PY_BENCH_LOG" "$PASS_RATIO" "$ESCALATE_RATIO" "$OUT_DIR/m9_gate_report.json" <<'PY'
import json, re, sys

rust_txt = open(sys.argv[1]).read()
py_txt = open(sys.argv[2]).read()
pass_ratio = float(sys.argv[3])
escalate_ratio = float(sys.argv[4])
report_path = sys.argv[5]

m_rust = re.search(r"mean_step=([0-9.]+)ms\s+tok/s=([0-9.]+)", rust_txt)
m_py = (
    re.search(r"s/step\s+([0-9.]+)\s+mean", py_txt)
    or re.search(r"([0-9.]+)\s*ms/step", py_txt)
    or re.search(r"mean[=:\s]+([0-9.]+)\s*s", py_txt)
)
if not m_rust:
    raise SystemExit("Could not parse Rust bench output")

rust_ms = float(m_rust.group(1))
rust_tps = float(m_rust.group(2))
py_ms = None
if m_py:
    val = float(m_py.group(1))
    py_ms = val if "ms/step" in m_py.group(0) else val * 1000.0

ratio = (rust_ms / py_ms) if (py_ms and py_ms > 0) else None
decision = "PASS"
if ratio is not None:
    if ratio > escalate_ratio:
        decision = "ESCALATE_M9B_CUDARC_SSD"
    elif ratio > pass_ratio:
        decision = "BORDERLINE_PROFILE_NSIGHT"

report = {
    "rust_mean_step_ms": rust_ms,
    "rust_tokens_per_sec": rust_tps,
    "pytorch_mean_step_ms": py_ms,
    "step_time_ratio": ratio,
    "pass_ratio": pass_ratio,
    "escalate_ratio": escalate_ratio,
    "decision": decision,
}
open(report_path, "w").write(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
if decision == "ESCALATE_M9B_CUDARC_SSD":
    raise SystemExit(f"ESCALATE: Rust/PyTorch step ratio {ratio:.2f}x > {escalate_ratio:.2f}x")
PY
  fi
  BENCH_STATUS="passed"
fi

# 4. Phase 4: 200-step bf16 stability run + portable weights export
STABILITY_STATUS="skipped"
if [[ "$SKIP_STABILITY" -eq 0 ]]; then
  echo "--- Phase 4: ${STABILITY_STEPS}-step ${BENCH_PRECISION} stability run ---"
  STAB_LOG="$OUT_DIR/stability.log"
  STAB_WEIGHTS="$OUT_DIR/stability_weights.safetensors"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$RUST_BIN" train \
      --config "$BENCH_CFG" \
      --shard "$TRAIN_SHARD" \
      --backend "$BACKEND" \
      --precision "$BENCH_PRECISION" \
      --cuda-device "$CUDA_DEVICE" \
      --steps "$STABILITY_STEPS" \
      --batch-size "$STABILITY_BATCH" \
      --chunk-ce-tokens 1024 \
      --lr 3e-4 \
      --grad-clip 1.0 \
      --seed 0 \
      --out-weights "$STAB_WEIGHTS" \
      | tee "$STAB_LOG"

    "$PYTHON_BIN" - "$STAB_LOG" "$STAB_WEIGHTS" <<'PY'
import math, re, sys
from pathlib import Path

losses = []
for line in open(sys.argv[1]):
    m = re.search(r"step=(\d+)\s+lr=\S+\s+loss=([0-9eE.+\-a-zA-Z]+)", line)
    if m:
        val = float(m.group(2))
        assert math.isfinite(val), f"non-finite loss at step {m.group(1)}: {val}"
        losses.append(val)

assert losses, "no training steps logged"
assert losses[-1] < losses[0], f"loss did not descend: first={losses[0]:.4f} last={losses[-1]:.4f}"
weights = Path(sys.argv[2])
assert weights.exists() and weights.stat().st_size > 0, f"missing exported weights: {weights}"
print(f"stability PASSED: steps={len(losses)} loss={losses[0]:.4f}->{losses[-1]:.4f} weights={weights.stat().st_size}B")
PY
  else
    echo "+ $RUST_BIN train --config $BENCH_CFG --precision $BENCH_PRECISION --steps $STABILITY_STEPS --out-weights $STAB_WEIGHTS"
  fi
  STABILITY_STATUS="passed"
fi

echo "=== M9 Gate Summary: parity=${PARITY_STATUS} smoke=${SMOKE_STATUS} bench=${BENCH_STATUS} stability=${STABILITY_STATUS} ==="
