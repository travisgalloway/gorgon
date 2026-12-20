"""Portable quantized-checkpoint driver (#168) — numpy + safetensors ONLY, no MLX/torch
import. Distinct from `scripts/quantize.py` (the #51 fake-quant MEASUREMENT driver,
which stays untouched): this script writes a REAL packed checkpoint — the format an
mlx-swift loader (`swift/engine/Sources/GorgonEngine/Quantization.swift`) consumes —
using the `mx.quantize`-compatible affine core (`src.eval.quantize.mlx_affine_quantize`).

    .venv/bin/python scripts/quantize_checkpoint.py \\
        --weights run/weights.safetensors --bits 8 --group-size 64 \\
        --out run/weights.q8.safetensors

    # int4 with the tied head kept at int8 (the accuracy lever the design doc flags):
    .venv/bin/python scripts/quantize_checkpoint.py \\
        --weights run/weights.safetensors --bits 4 --head-bits 8 \\
        --out run/weights.q4.safetensors

Prints a per-tensor size/error report and the whole-model packed/original byte totals
— the footprint evidence #168's acceptance criteria ask for (decode-speed and real
throughput are NOT measured here; see the design doc's note on that scope boundary).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.eval.quant_rotations import (
    ALLOWED_ROTATION_METHODS,
    apply_offline_rotations,
    validate_rotation_method,
)
from src.eval.quantize import (
    dequantize_engram_int8_rowwise,
    engram_int8_targets,
    quant_error,
    quant_targets,
    quantize_engram_int8_state_dict,
    quantize_portable_state_dict,
    w4_kv8_quant_targets,
)
from src.train.checkpoint import load_config_sidecar, load_weights_dict, save_weights


def _parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True,
                    help="portable weights.safetensors to quantize (its "
                         "<path>.config.json sidecar, if present, rides along)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output path (default: <weights>.q<bits>.safetensors)")
    ap.add_argument("--bits", type=int, default=8, choices=(2, 4, 8))
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--head-bits", type=int, default=None,
                    help="override bits for embedding.weight (the tied head); "
                         "defaults to 8 automatically when --bits 4 (see design doc)")
    ap.add_argument("--w4-kv8-policy", action="store_true",
                    help="apply W4+KV8 mixed-precision policy (#462): W4 (g64) for "
                         "in_proj/out_proj/attention/MoE experts, INT8 for embedding "
                         "and x_proj (B/C), FP16/FP32 for dt_proj/A_log/D/conv/router/norm")
    ap.add_argument("--rotation-method", type=str, default="none",
                    help=f"offline outlier suppression before quantization: "
                         f"{', '.join(ALLOWED_ROTATION_METHODS)} "
                         "(plain Hadamard/QuaRot is explicitly forbidden on Mamba-2)")
    ap.add_argument("--smooth-alpha", type=float, default=0.5,
                    help="Smooth-Fused migration strength in [0.0, 1.0] (default: 0.5)")
    ap.add_argument("--engram-int8", action="store_true",
                    help="quantize Engram tables to per-row symmetric INT8 (#550) "
                         "alongside standard affine quantization")
    ap.add_argument("--engram-int8-only", action="store_true",
                    help="quantize ONLY Engram tables to per-row symmetric INT8 (#550), "
                         "leaving all other weights untouched")
    ap.add_argument("--engram-scale-dtype", type=str, default="float16",
                    choices=("float16", "float32"),
                    help="dtype for per-row Engram INT8 scales (default: float16)")
    args = ap.parse_args(argv)
    try:
        args.rotation_method = validate_rotation_method(args.rotation_method)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if args.w4_kv8_policy:
        args.bits = 4
        args.head_bits = 8
    elif args.head_bits is None and args.bits == 4:
        args.head_bits = 8
    if args.out is None:
        if args.engram_int8_only:
            args.out = args.weights.with_suffix(".engram_i8.safetensors")
        else:
            args.out = args.weights.with_suffix(f".q{args.bits}.safetensors")
    return args


def main(argv=None) -> None:
    args = _parse_args(argv)

    sd = load_weights_dict(str(args.weights))
    config = load_config_sidecar(str(args.weights))
    if config is None:
        raise SystemExit(
            f"no <weights>.config.json sidecar found next to {args.weights} — a "
            f"quantized checkpoint without a MambaConfig sidecar cannot be "
            f"reconstructed by the Swift/Python loaders (only the quant block would "
            f"be written); re-run with weights that carry their config sidecar")

    if args.rotation_method != "none":
        sd = apply_offline_rotations(
            sd, config, method=args.rotation_method, alpha=args.smooth_alpha
        )

    want_engram_int8 = bool(args.engram_int8 or args.engram_int8_only)
    e_targets = engram_int8_targets(sd) if want_engram_int8 else []
    if args.engram_int8_only:
        targets = {}
        if not e_targets:
            raise SystemExit(
                "no Engram tables found in checkpoint for --engram-int8-only"
            )
        qsd, engram_block = quantize_engram_int8_state_dict(
            sd, targets=e_targets, scale_dtype=args.engram_scale_dtype
        )
        quant_block = {
            "mode": "affine",
            "group_size": args.group_size,
            "targets": {},
            "engram_int8": engram_block,
        }
    else:
        if args.w4_kv8_policy:
            targets = w4_kv8_quant_targets(sd, group_size=args.group_size)
        else:
            targets = quant_targets(sd, group_size=args.group_size, bits=args.bits,
                                    head_bits=args.head_bits)
        if want_engram_int8 and e_targets:
            # Avoid double-quantizing Engram tables with affine group_size if head_dim divides group_size.
            for ep in e_targets:
                targets.pop(ep, None)
        if not targets and not e_targets:
            raise SystemExit(
                f"no quantizable tensors found for group_size={args.group_size} "
                f"(check the weights actually have 2-D GEMM/embedding weights whose last "
                f"axis divides {args.group_size})")
        qsd, quant_block = quantize_portable_state_dict(sd, targets, group_size=args.group_size)
        if want_engram_int8 and e_targets:
            qsd, engram_block = quantize_engram_int8_state_dict(
                qsd, targets=e_targets, scale_dtype=args.engram_scale_dtype
            )
            quant_block["engram_int8"] = engram_block

    print(f"[quantize_checkpoint] {args.weights} -> {args.out}")
    print(f"[quantize_checkpoint] bits={args.bits} group_size={args.group_size} "
          f"head_bits={args.head_bits} rotation={args.rotation_method} "
          f"w4_kv8={args.w4_kv8_policy} engram_int8={want_engram_int8} "
          f"targets={len(targets)} engram_tables={len(e_targets)}")

    orig_bytes = 0
    packed_bytes_total = 0
    per_tensor = []
    e_target_set = set(e_targets)
    for name, arr in sd.items():
        arr = np.asarray(arr)
        orig_bytes += arr.nbytes
        module_path = name[: -len(".weight")] if name.endswith(".weight") else None
        if module_path is not None and module_path in targets:
            w_key, s_key, b_key = (f"{module_path}.weight", f"{module_path}.scales",
                                   f"{module_path}.biases")
            packed_size = qsd[w_key].nbytes + qsd[s_key].nbytes + qsd[b_key].nbytes
            packed_bytes_total += packed_size
            from src.eval.quantize import mlx_affine_dequantize, unpack_uint32_codes
            codes = unpack_uint32_codes(qsd[w_key], targets[module_path], arr.shape[-1])
            deq = mlx_affine_dequantize(codes, qsd[s_key], qsd[b_key], args.group_size)
            err = quant_error(arr, deq)
            per_tensor.append({"name": name, "shape": arr.shape,
                               "orig_bytes": arr.nbytes, "packed_bytes": packed_size,
                               **err})
        elif module_path is not None and module_path in e_target_set:
            w_key, s_key = f"{module_path}.weight", f"{module_path}.scales"
            packed_size = qsd[w_key].nbytes + qsd[s_key].nbytes
            packed_bytes_total += packed_size
            deq = dequantize_engram_int8_rowwise(qsd[w_key], qsd[s_key])
            err = quant_error(arr, deq)
            per_tensor.append({"name": name, "shape": arr.shape,
                               "orig_bytes": arr.nbytes, "packed_bytes": packed_size,
                               **err})
        else:
            packed_bytes_total += arr.nbytes

    for t in sorted(per_tensor, key=lambda t: -t["rel_rms"])[:10]:
        print(f"  {t['name']:<40} {str(t['shape']):<18} "
              f"{t['orig_bytes']/1024:8.1f} KiB -> {t['packed_bytes']/1024:8.1f} KiB   "
              f"rel_rms={t['rel_rms']:.4f} rel_max={t['rel_max']:.4f}")

    compression = orig_bytes / packed_bytes_total if packed_bytes_total else 0.0
    print(f"[quantize_checkpoint] model_orig_bytes={orig_bytes} "
          f"model_packed_bytes={packed_bytes_total} compression={compression:.2f}x")

    save_weights(qsd, str(args.out), config=config, quant=quant_block)
    print(f"[quantize_checkpoint] wrote {args.out} (+ .config.json with the quant block)")


if __name__ == "__main__":
    main()
