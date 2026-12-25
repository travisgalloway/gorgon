# Tasks: CUDA Wave 2 — Unbroken `torch.compile` for `MoEBlock` and `torch.library.custom_op` Grouped GEMM

## 1. Custom-Op Registration for Triton Grouped GEMM

- [x] 1.1 Register `gorgon::triton_grouped_mm` and `gorgon::triton_grouped_mm_db` via `torch.library.custom_op` with `register_fake` and `register_autograd` in `src/model/cuda_backend.py`, and route `_triton_grouped_mm` through `torch.ops.gorgon.triton_grouped_mm`. Verify fake/op registration in `tests/test_cuda_moe.py`.

## 2. Unbroken `MoEBlock` Regional Compilation

- [x] 2.1 Replace Python `int` `_n_routed` mutation with non-persistent 0-d `int64` buffer `_n_routed_t` in `MoEBlock`, update `pop_routing_stats` / `pop_routing_stats_tensors` / `pop_moe_routing_stats`, remove `@_dynamo_disable` from `MoEBlock.forward` and `_run_grouped_mm_3d` (isolating only the dynamic-sync fallback helpers), and verify compiled `MoEBlock` forward+backward parity and stats in `tests/test_cuda_moe.py`.

## 3. Verification

- [x] 3.1 Run `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_cuda_moe.py -q -rs` and confirm all tests pass.
