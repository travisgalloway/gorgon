# Prior Art and Related Works

Gorgon builds on open research and open-source ML systems. This page links the papers, models, and frameworks behind Gorgon's architecture and Rust stack.

---

## 1. State-Space Models and Linear Recurrence

- **Mamba (Gu & Dao, 2023)**, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* ([arXiv:2312.00752](https://arxiv.org/abs/2312.00752), [state-spaces/mamba](https://github.com/state-spaces/mamba)). Introduced input-dependent selective SSMs with hardware-aware scans.
- **Mamba-2 / SSD (Dao & Gu, 2024)**, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* ([arXiv:2405.21060](https://arxiv.org/abs/2405.21060)). Established the chunked matrix-multiplication duality (**SSD**) used by Gorgon's Mamba-2 mixer layers.
- **Gated DeltaNet (Yang et al., 2024)**, *Gated Delta Networks: Improving Mamba2 with Delta Rule* ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)). Basis for Gorgon's Option C Phase-Rotated Trapezoidal **GDN-2** mixer for state-tracking extrapolation.
- **Flash Linear Attention (`fla`)**, [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention). Triton kernel library for linear attention, DeltaNet, and SSMs, used as an optional reference backend in Gorgon's Python parity stack.
- **RWKV**, [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM) ([arXiv:2305.13048](https://arxiv.org/abs/2305.13048)). Demonstrated pure-recurrent LLM scaling with constant-memory inference.

## 2. Hybrid SSM and Attention Models

- **Jamba (AI21 Labs, 2024)**, *Jamba: A Hybrid Transformer-Mamba Language Model* ([arXiv:2403.19887](https://arxiv.org/abs/2403.19887)). Demonstrated interleaving Mamba, Attention, and sparse MoE layers for long-context efficiency and recall.
- **Zamba / Zamba2 (Zyphra, 2024)**, *Zamba: A Compact 7B SSM Hybrid Model* ([arXiv:2405.16712](https://arxiv.org/abs/2405.16712)). Showed compact SSM-attention hybrids with small KV caches.
- **Hymba (NVIDIA, 2024)**, *Hymba: A Hybrid-head Architecture for Small Language Models* ([arXiv:2411.13676](https://arxiv.org/abs/2411.13676)). Explored hybrid SSM/attention ratios for small, high-throughput models.
- **Nemotron-H (NVIDIA, 2025)**, *Nemotron-H: A Family of Accurate, Efficient Hybrid Mamba-Transformer Models* ([arXiv:2504.03624](https://arxiv.org/abs/2504.03624)). Validated ~8–15% attention ratios at scale.
- **Bamba (IBM / Princeton, 2024)**, [foundation-model-stack/bamba](https://github.com/foundation-model-stack/bamba). Open-weights Mamba-2 hybrid model.

## 3. Sparse MoE, Attention Refinements and Conditional Memory

- **DeepSeek-V2 & DeepSeek-V3 (DeepSeek-AI, 2024)**, ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434), [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). Basis for Gorgon's **auxiliary-loss-free MoE load balancing** (`moe_route_bias`), **shared plus fine-grained routed experts**, and **Multi-Token Prediction (MTP)** heads.
- **Mixtral (Mistral AI, 2024)**, *Mixtral of Experts* ([arXiv:2401.04088](https://arxiv.org/abs/2401.04088)). Early open sparse MoE model family for local deployment.
- **OLMo / OLMo-2 (AI2, 2024)**, [allenai/OLMo](https://github.com/allenai/OLMo) ([arXiv:2501.00656](https://arxiv.org/abs/2501.00656)). Reference for open training data, QK-Norm stability, evaluation transparency, and clean-license discipline.
- **Gated Attention (SDPA Output Gating)**, *Gated Attention for Large Language Models* (Qwen team, [arXiv:2505.06708](https://arxiv.org/abs/2505.06708)). Basis for Gorgon's sigmoid output gating on GQA layers to eliminate attention sinks.
- **Engram / Conditional $N$-gram Memory**, hash-indexed $O(1)$ embedding tables for static pattern recall without increasing active FLOPs (see [`docs/design/01-architecture.md`](design/01-architecture.md)).

## 4. Optimization, Post-Training and Quantization

- **Muon Optimizer (Keller Jordan, 2024)**, [KellerJordan/Muon](https://github.com/KellerJordan/Muon) and **Moonlight / MuonClip** ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)). Orthogonalized momentum updates for 2D hidden matrices with RMS scaling and QK-clip stability.
- **WSD Schedule (MiniCPM, Hu et al., 2024)**, *MiniCPM: Unveiling the Potential of Small Language Models* ([arXiv:2404.06395](https://arxiv.org/abs/2404.06395)). Introduced Warmup-Stable-Decay training for flexible token budgets and checkpoint souping.
- **DPO (Rafailov et al., 2023)**, *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)). Preference alignment without a separate reward model.
- **DeepSeek-R1 & GRPO (DeepSeek-AI, 2025)**, ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) and **DAPO** ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)). Group-relative RL with verifiable rewards (**RLVR**) for reasoning and code.
- **MambaQuant / Quamba2 (2025)**, ([arXiv:2501.13484](https://arxiv.org/abs/2501.13484)). Offline KLT/Smooth rotation quantization for SSMs, informing Gorgon's W4A16 + KV8 pipeline.
- **S\* Test-Time Scaling (Li et al., 2025)**, ([arXiv:2502.14382](https://arxiv.org/abs/2502.14382)). Execution-grounded parallel debugging and pairwise distinguishing test selection, implemented in `gorgon-agent`.

## 5. Rust ML and Local Inference Ecosystem

- **Burn** ([tracel-ai/burn](https://github.com/tracel-ai/burn)) and **CubeCL** ([tracel-ai/cubecl](https://github.com/tracel-ai/cubecl)). Rust deep-learning framework and portable GPU kernel language (Metal/WGPU and CUDA) powering primary training (`gorgon-train`) and GPU serving (`gorgon-serve --engine burn`).
- **Candle** ([huggingface/candle](https://github.com/huggingface/candle)). Minimalist Rust ML framework powering the CPU-safe fallback serving engine (`gorgon-serve --engine candle`).
- **HuggingFace `tokenizers`** ([huggingface/tokenizers](https://github.com/huggingface/tokenizers)). Standard `tokenizer.json` format emitted and consumed by `gorgon-tok`.
- **MLX** ([ml-explore/mlx](https://github.com/ml-explore/mlx)). Apple Silicon array framework used in Gorgon's legacy Python parity reference stack.
- **llama.cpp** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)). Quantized local LLM inference on consumer laptops and Apple Silicon.
