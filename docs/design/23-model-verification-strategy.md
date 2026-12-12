# Model Architecture Verification Strategy

**Status:** Adopted design & verification backlog (`#480`–`#485`)  
**Scope:** End-to-end verification of Gorgon's Mamba-2 / Option C GDN-2 + MLA MoE hybrid, Engram conditional memory, Soft-MTP, distributed training (`FSDP2` + `EP`), stateful serving seam (`snapshot`/`rewind`), and planned Rust harness (`harness/`).

**Summary:** Frontier and open-weight LLM labs do not use Lean 4 or formal theorem proving to verify full model architectures, distributed training, or serving stacks — they rely on a **4-stage empirical verification ladder** (autograd/causality parity, $\mu$P/stability audits, synthetic mechanistic stress-tests, and 3-point IsoFLOP ablations) while applying formal methods **underneath** frozen kernels and **around** the model at protocol/grammar/tool boundaries. For Gorgon, we adopt this 4-stage ladder paired with lightweight non-Lean formal tools (**Quint** for the stateful `snapshot`/`rewind` seam, **Kani** for `harness/`, **`jaxtyping` + Hypothesis + Herbie** for contracts and scalar numerics), reserving **Lean 4** strictly for optional one-off algebraic design proofs.

---

## 1. Industry Reality Check (2023–2026)

Most public "formal methods" announcements from AI labs (OpenAI math provers, Mistral's Leanstral, Anthropic's Prove2Me) are about **using LLMs to prove external math or software**, not verifying the LLM itself. Across real AI systems, formal verification splits cleanly into three zones:

```mermaid
flowchart LR
    subgraph Small["Safety-Critical Models (10^3–10^6 params)"]
        S1["Avionics (ACAS Xu, TaxiNet)<br/>Robotics & Control"] --> S2["INSIDE THE WEIGHTS<br/>alpha,beta-CROWN, Marabou 2.0,<br/>CORA/POLAR, Lyapunov/CBF + Simplex RTA"]
    end

    subgraph Frontier["Frontier & Open-Weight LLMs (10^8–10^12 params)"]
        F1["Architecture, Training & Serving<br/>(Llama, DeepSeek, Gemini, vLLM, MLX, llama.cpp)"] --> F2["EMPIRICAL ONLY<br/>Golden-logit parity, bitwise resume,<br/>SymInt runtime guards, SDC checks"]
        F3["Custom Accelerator Kernels<br/>(TPU Pallas, CUDA PTX, CUTLASS)"] --> F4["EMERGING FORMAL (2025–2026)<br/>LePallas (Lean 4), TensorLean (PTX),<br/>CuTe DSL static schedule checks"]
        F5["Outputs & Agent Tool Calls<br/>(Bedrock, vLLM/SGLang, Agents)"] --> F6["PRODUCTION FORMAL AROUND MODEL<br/>XGrammar/llguidance CFGs, AWS SMT<br/>Automated Reasoning, Cedar/CaMeL/FIDES"]
    end
```

* **Frontier & Open-Weight LLM Labs (Empirical Baseline):** Meta ([Llama 3, `arXiv:2407.21783`](https://arxiv.org/abs/2407.21783)), DeepSeek ([DeepSeek-V3, `arXiv:2412.19437`](https://arxiv.org/html/2412.19437v1)), NVIDIA ([Megatron-Core](https://github.com/NVIDIA/Megatron-LM/discussions/7497), [CUTLASS 4.x CuTe DSL](https://docs.nvidia.com/cutlass/4.8.0/media/docs/pythonDSL/ts_general/ts_validation.html)), Anthropic, OpenAI, and open-source engines (`vLLM`, `SGLang`, `llama.cpp`, `MLX`, `ONNX Runtime`, `TVM`) rely on golden-logit parity, bitwise-deterministic save/resume, hardware fault/SDC detection, and PyTorch `SymInt` runtime guards.
* **Underneath the Model (Emerging 2025–2026 Kernel Layer):** Google's [**LePallas**](https://arxiv.org/html/2612.14168) (Lean 4 on TPU Mosaic MLIR) and Columbia/CertiK's [**TensorLean**](https://arxiv.org/abs/2612.05654) / [**Volta**](https://arxiv.org/abs/2511.12638) (Lean 4 + SMT on NVIDIA PTX for FlashAttention/DeepGEMM) verify frozen accelerator kernels.
* **Inside the Weights (Tiny Safety-Critical Networks Only):** Avionics (ACAS Xu, NASA TaxiNet under EASA / SAE ARP6983 / ASTM F3269 Simplex RTA) and robotics/control (CORA, POLAR, Lyapunov/CBF shields) verify $10^3$–$10^6$ parameter networks. Even in [**VNN-COMP 2024/2025**](https://arxiv.org/abs/2512.19007), leading verifiers ($\alpha,\beta$-CROWN, NeuralSAT, PyRAT) top out at miniaturized 2–3 layer Vision Transformers (68k–76k params).
* **Around the Model (Production LLM Guardrails):** Grammar-guided decoding ([**XGrammar**](https://arxiv.org/abs/2411.15100), [**llguidance**](https://github.com/guidance-ai/llguidance), [**SynCode**](https://arxiv.org/abs/2403.01632)), SMT policy checks ([AWS Bedrock Automated Reasoning](https://aws.amazon.com/blogs/aws/minimize-ai-hallucinations-and-deliver-up-to-99-verification-accuracy-with-automated-reasoning-checks-now-available/)), and formal agent/tool shields (**AWS Cedar**, [**CaMeL**](https://arxiv.org/abs/2503.18813), [**FIDES**](https://arxiv.org/abs/2505.23643), [**AgentSpec**](https://arxiv.org/abs/2503.18666), [**Progent**](https://arxiv.org/abs/2504.11703)).

---

## 2. Formal Methods Decision: Adopted Stack vs. Rejected Alternatives

### Why Not a Continuous Lean 4 CI Mirror?
Lean 4 projects ([**TorchLean**](https://arxiv.org/abs/2602.22631), [**`srush/lean-transformer`**](https://github.com/srush/lean-transformer), [**Masked Attention Pooling**](https://arxiv.org/abs/2610.17132), `FloatLib`) can prove isolated algebraic identities over $\mathbb{R}$ (such as SSD/GDN-2 chunked scan equivalence, `reset_mask` non-interference, and MoE conservation). However, maintaining a live Lean 4 mirror alongside a fast-moving PyTorch/CUDA/MLX/Swift research model incurs high Mathlib/spec churn and still leaves an unbridged **spec-to-implementation gap** to Python/CUDA/MLX. We reserve Lean 4 (+ AI provers like DeepSeek-Prover-V2 / Aristotle) strictly for optional **one-off design-time derivations**.

### Adopted Non-Lean Verification Stack (Option 1: Pragmatic SMT + Model Checking)

| Gorgon Layer | Adopted Tooling | Why Chosen |
| :--- | :--- | :--- |
| **Model Math & Cross-Backend Oracle** | `fp64` reference oracle + `src/conformance/` + `SymPy` | Only practical way to guard both CUDA and MLX (`~1e-4` fp32 rel + calibrated low-p KL in `src/conformance/tolerances.py`). |
| **Scalar Nonlinear Formulas** | [**Herbie**](https://herbie.uwplse.org/) (design-time) | Catches catastrophic cancellation in `dt_bias` inverse-softplus, RMSNorm, and GDN-2 `q_t / \|\|q_t\|\|_2` normalization. |
| **Shapes & Seam Contracts** | [**`jaxtyping`**](https://github.com/patrick-kidger/jaxtyping) + `beartype` + **Hypothesis** PBT | Works uniformly across both PyTorch and MLX at `src/model/interface.py`; fuzzes `MambaConfig`, unaligned `seg_ids`, and `uint64` Engram hashing. |
| **Stateful Protocols** | [**Quint**](https://quint.sh) (typed TLA+ → [Apalache](https://apalache-mc.org/)/Z3) | Exhaustively checks `snapshot`/`rewind` deep-copy isolation ([20-cross-platform-harness.md](20-cross-platform-harness.md)) and replays traces against `src/serve/server.py`. |
| **Rust Agent Harness (`harness/`)** | [**Kani**](https://github.com/model-checking/kani) (`cargo kani` in CI) | Zero-annotation bounded model checking for sandbox/path guards, SSE/JSON framing, and panic/overflow freedom. |
| **Frozen CUDA/PTX Kernels (Later)** | [**Volta**](https://arxiv.org/abs/2511.12638) / [**TensorLean**](https://arxiv.org/abs/2612.05654) (optional) | Only after custom CUDA/Triton kernels freeze. *Note: No formal verifier exists for Apple Metal / MLX shaders.* |

---

## 3. The 4-Stage Architecture Verification Ladder

```mermaid
flowchart LR
    S1["Stage 1: Implementation & Autograd<br/>(Seconds–Minutes, CPU/1 GPU)<br/>Jacobian causality, fp64 gradcheck,<br/>grad_ckpt p.grad, FSDP2/EP grad parity"] --> S2["Stage 2: Scaling & Stability Audit<br/>(Minutes–Hours, 1 GPU)<br/>Step-0 loss ≈ ln(V), μP/CompleteP coord check,<br/>Wortsman LR sweep, 16x context state norm"]
    S2 --> S3["Stage 3: Mechanistic Stress-Tests<br/>(Minutes–Hours, 1 GPU)<br/>MQAR, MAD, Parity/ModArith/S5,<br/>MoE random-router control, Engram CKA"]
    S3 --> S4["Stage 4: Controlled Scaling Gate<br/>(Days, Multi-GPU)<br/>3-point IsoFLOP curves, matched LR,<br/>multi-seed noise floor, RULER/NIAH"]
```

1. **Stage 1 — Implementation & Autograd Correctness (`#480`, `#481`, `#482`):**
   * Jacobian / backward causality ($\|\partial L_t / \partial X_{>t}\| = 0$) and cross-document isolation ($\|\partial L_{\text{doc } A} / \partial X_{\text{doc } B}\| = 0$) including under `grad_checkpoint=True`.
   * Per-parameter `p.grad` exactness for `grad_checkpoint=True` vs. `False`, CUDA↔MLX backward parity, and 2-rank FSDP2 / EP vs. 1-rank loss & `p.grad.full_tensor()` parity.
   * Hypothesis fuzzing of `MambaConfig.validate()`, unaligned `seg_ids` / `L % chunk_size != 0`, Engram `uint64` wraparound, and a shared Python↔Swift tolerance contract.
2. **Stage 2 — Scaling & Numerical Stability Audits (`#483`, `#484`):**
   * Step-0 health assertions ($\text{loss}_0 \approx \ln(V)$, fresh-init MoE router entropy $\approx \ln(E)$, CUDA `dt_bias` timescales, finite non-zero step-0 grads) and fast overfit-one-batch gate across all config toggles.
   * `scripts/coord_check.py`: $\mu$P / [CompleteP (`arXiv:2505.01618`)](https://arxiv.org/abs/2505.01618) width-sweep activation RMS check + [Wortsman LR-sensitivity sweep (`arXiv:2309.14322`)](https://arxiv.org/abs/2309.14322) logging attention max pre-softmax logit $S_{\max}^h$ (`QK-Clip` $\tau \approx 100$), grad-norm spike score ([OLMo 2](https://arxiv.org/abs/2501.00656)), MoE load CV ($\sigma/\mu < 0.05$), and Muon vs. AdamW update RMS ([Moonlight](https://arxiv.org/abs/2502.16982)).
   * $1\times \to 16\times$ context-length recurrent state-norm $\|S_t\|_F$ audit (critical for asymmetric erase/write stability in Option C GDN-2).
3. **Stage 3 — Synthetic Mechanistic Stress-Tests (`#484` + existing `src/eval/`):**
   * Existing: MQAR (`src/eval/retrieval_probe.py`), NIAH/Phonebook/Copy (`src/eval/probes.py`), `src/eval/code_needle.py`, `src/eval/long_context.py`.
   * New: **Parity**, **Modular Arithmetic**, and **$S_5$ Permutation Composition** ([`2404.08819`](https://arxiv.org/abs/2404.08819), [`2411.12537`](https://arxiv.org/abs/2411.12537), [`2412.06464`](https://arxiv.org/abs/2412.06464), [`2603.15569`](https://arxiv.org/abs/2603.15569)) to mathematically separate scalar-$A$ Mamba-2 from Phase-Rotated Option C GDN-2 ([22-gdn2-phase-hybrid.md](22-gdn2-phase-hybrid.md)) in minutes; plus MoE random-router control and Engram ([`2601.07372`](https://arxiv.org/abs/2601.07372)) iso-param / CKA probes.
4. **Stage 4 — Controlled 3-Point IsoFLOP Gate:**
   * Compare architectural candidates across $\ge 3$ active-FLOP tiers with matched LR (or verified $\mu$P transfer) and 2–3 seed noise floor $\sigma_{\text{loss}}$ at the smallest tier, requiring $> 2\text{--}3\times \sigma_{\text{loss}}$ wins on both held-out code BPB and retrieval/state-tracking probes before the 50B–70B MVP run.

---

## 4. Backlog Mapping

| Issue | Priority | Scope | Roadmap Stage |
| :--- | :--- | :--- | :--- |
| `#480` | **P0** | Close FSDP2 2-rank vs. 1-rank loss/grad & EP backward parity gaps in `tests/test_cuda_distributed.py` | Stage 2 (pre-cloud gate) |
| `#481` | **P1** | Backward Jacobian causality, cross-doc isolation, `grad_checkpoint` `p.grad` exactness, and CUDA↔MLX backward parity | Stage 2 |
| `#482` | **P1** | `jaxtyping` + `beartype` on `ModelInterface`, Hypothesis fuzzing (`MambaConfig`, unaligned `seg_ids`, Engram `uint64`), shared Python↔Swift tolerance schema | Stage 2 |
| `#483` | **P1** | Step-0 init health checks, `scripts/coord_check.py` ($\mu$P width sweep + Wortsman LR sweep), and overfit-one-batch gate | Stage 2 |
| `#484` | **P1** | Option C GDN-2 state-tracking synthetics (Parity / ModArith / $S_5$), $16\times$-context state-norm audit, and Herbie scalar audit | Stage 2 (gates backbone freeze) |
| `#485` | **P2** | Quint state-machine spec + trace replay for `snapshot`/`rewind` (`#465`) and `cargo kani` CI harnesses for `harness/` (`#466`) | Stage 5 (Rust harness pivot) |
