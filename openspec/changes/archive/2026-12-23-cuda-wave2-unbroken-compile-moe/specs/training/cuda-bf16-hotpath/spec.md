## ADDED Requirements

### Requirement: Custom-Op Registered Triton Grouped GEMM
`_triton_grouped_mm` in `src/model/cuda_backend.py` MUST be exposed through `torch.library.custom_op` (`gorgon::triton_grouped_mm` with `register_fake` and `register_autograd`) so TorchDynamo and TorchInductor trace `_triton_grouped_mm` without graph breaks while preserving exact forward, `dA`, `dB`, and empty-expert zero-gradient semantics.

#### Scenario: Triton grouped GEMM custom op registers fake and autograd metadata
- **WHEN** `torch.ops.gorgon.triton_grouped_mm` is inspected after importing `src/model/cuda_backend.py`
- **THEN** the custom op exists with a fake tensor implementation returning shape `(a.shape[0], b.shape[2])` and dtype `a.dtype`.

### Requirement: Unbroken Regional Compilation of MoEBlock Fast Path
`MoEBlock.forward` and `_run_grouped_mm_3d` MUST NOT be unconditionally decorated with `@_dynamo_disable`. Routing token counts MUST be accumulated in a non-persistent tensor buffer (`_n_routed_t`) rather than mutating a Python `int` attribute inside `forward`, so `torch.compile` traces `MoEBlock` (router, top-k, permute, grouped GEMM, SwiGLU, unpermute, shared experts, residual) without graph breaks on the `_Fused3DExperts` grouped-GEMM path.

#### Scenario: MoEBlock forward compiles cleanly under torch.compile without Dynamo errors
- **WHEN** a `MoEBlock` with `moe_fused_3d=True` is compiled with `torch.compile` and executed on forward + backward
- **THEN** outputs and gradients match eager execution within FP32 tolerance and routing stats (`load`, `entropy`, `n_tokens`) remain exact.
