# Spec Delta

## ADDED Requirements

### Requirement: Fused Linear Cross-Entropy with graceful reference fallback
The CUDA training backend MUST support optional Fused Linear Cross-Entropy (via `Liger-Kernel` or `Cut Cross-Entropy`) configured via `fused_cross_entropy`, computing loss and gradients directly from post-norm hidden states without materializing full `(B, L, V)` logits, and MUST fall back gracefully to the PyTorch reference cross-entropy when neither optional kernel package is installed while matching the reference within `<= 1e-4` relative tolerance in fp32.

#### Scenario: Fused linear cross-entropy parity with reference
- **WHEN** a CUDA training step runs with `fused_cross_entropy` enabled on a host with `liger-kernel` or `cut-cross-entropy` installed
- **THEN** the computed scalar loss and parameter gradients match the PyTorch reference cross-entropy within `<= 1e-4` relative tolerance in fp32

#### Scenario: Graceful fallback when optional fused CE package is absent
- **WHEN** `fused_cross_entropy` is enabled on a host without `liger-kernel` or `cut-cross-entropy` installed
- **THEN** the backend logs a single fallback notice and executes the standard PyTorch cross-entropy path without raising `ImportError`

### Requirement: Regional per-block torch.compile for fast spot JIT restarts
The CUDA backend MUST support a `torch_compile_regional` mode that compiles repeated layer blocks individually rather than the entire unrolled model graph, reducing spot-instance JIT cold-start recompilation latency while preserving fp32 numerical parity (`<= 1e-4` rel) with eager execution.

#### Scenario: Regional compile matches eager forward and backward
- **WHEN** a CUDA model is instantiated with `torch_compile_regional: true`
- **THEN** each layer block is compiled independently and forward logits and gradients match eager execution within `<= 1e-4` relative tolerance in fp32
