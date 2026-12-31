# Gorgon Primer and Glossary

This guide explains what Gorgon does in plain English, walks through the end-to-end pipeline, and defines the acronyms used across the repository.

---

## 1. Hybrid Models in Laptop Memory

Most modern coding models are pure **Transformers**. Every time a Transformer generates a new token, it attends to every previous token in the conversation using a memory buffer called the **KV cache**. As source files and multi-turn sessions grow, the KV cache grows linearly with sequence length. That growth consumes gigabytes of RAM and slows generation.

**State-Space Models (SSMs)** like **Mamba-2** compress the conversation so far into a **small, fixed-size running summary** (a recurrent state) and update that state one token at a time. Fixed-size state provides **constant memory** and steady generation speed even on long inputs. The trade-off is that a compressed summary can lose exact details, such as a variable name 10,000 tokens earlier.

**Gorgon combines both mechanisms.**
- **SSM layers (~86%, Mamba-2)** keep memory small and generation fast.
- **Attention layers (~14%, Gated GQA)** restore exact lookup across files.
- **Sparse Mixture-of-Experts (MoE)** stores coding knowledge across 32 specialist sub-networks (experts), activating **4 experts** per token. A ~5B-parameter model therefore runs with the compute cost of a ~1.1B model.
- **Quantization (W4A16 + INT8)** packs weights into 4-bit and 8-bit integers so the full `0.1.0` model fits in **~3.1 GiB** of memory and runs at **78+ tokens/second** on an Apple M1 Pro laptop.

---

## 2. End-to-End Pipeline

```mermaid
flowchart LR
  Data["1. Clean Data<br/>Open-license code & docs"] --> Tok["2. Tokenizer<br/>gorgon-tok (BPE + FIM)"]
  Tok --> Pre["3. Pretraining<br/>gorgon-train (Next-token prediction)"]
  Pre --> Post["4. Post-Training<br/>SFT → RLVR → DPO"]
  Post --> Quant["5. Quantization<br/>Shrink weights to ~3.1 GiB"]
  Quant --> Serve["6. Local Serving<br/>gorgon-serve (Burn / Candle)"]
  Serve --> Agent["7. Coding Agent<br/>gorgon CLI (read/edit/run tools)"]
```

1. **Collect clean-license data.** Gather open-source code and technical text (for example, Stack-v2 and Essential-Web). Filter out low-quality and duplicate files, and exclude benchmarks and commercial-model outputs.
2. **Tokenize and pack (`gorgon-tok`).** Convert text into integer IDs from a 49,152-token vocabulary (**BPE**). Arrange code files for **Fill-in-the-Middle (FIM)** so the model learns inline edits as well as top-to-bottom generation.
3. **Pretrain (`gorgon-train`).** Train the model from random weights on tens of billions of tokens to predict the next token. Progress is measured with **BPB** (lower is better).
4. **Post-train (SFT → RLVR → DPO).**
   - **SFT** teaches chat formatting, reasoning traces (`<think>...</think>`), and tool calling.
   - **RLVR** runs the model on real coding tasks and assigns reward only when compilers, typecheckers (`tsc`), and unit tests pass inside a sandbox.
   - **DPO** aligns style using pairs of preferred (concise, clean) and rejected (verbose, buggy) answers.
5. **Quantize.** Compress model weights from 16-bit floats to 4-bit integers (`W4A16`) and lookup tables to 8-bit integers (`INT8`).
6. **Serve locally (`gorgon-serve`).** Run a local HTTP server on a laptop or training pod using Rust and GPU kernels (**Burn / CubeCL** on Metal/CUDA, or **Candle** on CPU).
7. **Code with the agent (`gorgon`).** A cross-platform Rust CLI (`gorgon run`, `gorgon repl`) connects to `gorgon-serve` and exposes workspace-scoped tools to read files, apply edits, and run commands.

---

## 3. Glossary of Acronyms and Key Terms

### Architecture and Model Components
| Term | Full Name / Meaning | Role in Gorgon |
|---|---|---|
| **SSM** | State-Space Model | Sequence layer that maintains a fixed-size running state rather than a growing attention cache. |
| **Mamba-2 / SSD** | Structured State-Space Duality | SSM formulation that runs as matrix multiplies during training and as an $O(1)$ recurrence during generation. |
| **GDN-2** | Gated DeltaNet-2 | Linear-recurrence mixer candidate for Gorgon `0.5.0` with stronger algorithmic state tracking. |
| **GQA** | Grouped-Query Attention | Attention variant where multiple query heads share fewer key/value heads, cutting KV cache memory. |
| **QK-Norm** | Query-Key Normalization | Normalizes attention queries and keys before dot-products to prevent training instability and spikes. |
| **RoPE** | Rotary Position Embedding | Encodes token positions via rotation angles; scaling `rope_base` extends context length from 8k to 32k+. |
| **KV Cache** | Key-Value Cache | Memory buffer storing past attention keys and values so the model does not recompute earlier tokens. |
| **MoE** | Mixture of Experts | Replaces one dense feed-forward layer with many smaller expert networks; a router activates only the top-$k$ (4 of 32) per token. |
| **LatentMoE** | Latent Mixture of Experts | Projects activations into a smaller dimension before running MoE experts to save memory bandwidth. |
| **Engram** | Conditional $N$-gram Memory | Hash-table lookup for common token patterns that adds model capacity with almost zero extra compute. |
| **Block AttnRes** | Block Attention Residuals | Learned weighted combinations of earlier layer blocks rather than plain residual sums. |
| **MTP / Soft-MTP** | Multi-Token Prediction | Lightweight heads that predict 2–3 tokens ahead so the server can verify them in parallel (speculative decoding). |

### Data, Tokenization and Training
| Term | Full Name / Meaning | Role in Gorgon |
|---|---|---|
| **BPE** | Byte-Pair Encoding | Compression-style tokenizer that merges frequent byte and character pairs into subword tokens. |
| **FIM / AST-FIM / SPM** | Fill-in-the-Middle (AST-aligned / Suffix-Prefix-Middle) | Training format where the middle of a function is moved to the end so the model learns inline code completion. |
| **WSD** | Warmup-Stable-Decay | Learning-rate schedule that stays flat during main training and decays at the end for resume or extension flexibility. |
| **Muon / AdamW** | Optimizers | **Muon** updates 2D weight matrices using orthogonalized gradients; **AdamW** updates embeddings, norms, and 1D parameters. |
| **FSDP / EP / ZeRO** | Distributed Training Strategies | Methods to split model weights, experts, or optimizer states across multiple GPUs. |
| **SFT** | Supervised Fine-Tuning | Teaches the base model chat turns, `<think>` reasoning, and tool calls using curated examples. |
| **RLVR** | Reinforcement Learning with Verifiable Rewards | Trains the model with objective rewards from compilers, linters, and test suites. |
| **GRPO / GSPO / DAPO** | Group-Relative Policy Optimization variants | RL algorithms that sample several candidate solutions per prompt and reinforce solutions that pass verification. |
| **DPO** | Direct Preference Optimization | Aligns model outputs using pairs of chosen and rejected completions without a separate reward model. |
| **LSP** | Language Server Protocol | Editor protocol (such as `tsserver`) used **only** during offline RLVR reward checking in Python/Linux, never in live inference. |

### Quantization, Serving and Evaluation
| Term | Full Name / Meaning | Role in Gorgon |
|---|---|---|
| **W4A16 / KV8 / INT8** | Precision Formats | 4-bit weights with 16-bit activations (`W4A16`), 8-bit KV cache (`KV8`), and 8-bit Engram tables (`INT8`). |
| **BPB** | Bits Per Byte | Tokenizer-independent measure of language-model quality (lower indicates better compression of unseen code). |
| **tok/s** | Tokens Per Second | Generation speed; higher values indicate faster interactive coding responses. |
| **TTFT** | Time To First Token | Latency from sending a prompt until the first generated token streams back. |
| **MFU** | Model FLOPs Utilization | Percentage of a GPU's theoretical math throughput achieved during training. |
| **TTS / S\*** | Test-Time Scaling | Spending extra compute at inference time (generating multiple candidates, running tests, picking the winner) to improve accuracy. |
| **Burn / CubeCL / Candle** | Rust ML Frameworks | **Burn** and **CubeCL** power GPU training (`gorgon-train`) and GPU serving (`gorgon-serve --engine burn`); **Candle** provides the CPU-safe serving fallback. |
| **MLX** | Apple Machine Learning Framework | Used in Gorgon's deprecated Python reference stack for fp32 numerical parity checks on Apple Silicon. |
| **Parity (`<= 1e-4`)** | Numerical Parity | Checking that two implementations (such as the Python fp32 reference and a Rust GPU kernel) produce matching outputs within `0.01%`. |

---

## Next Steps

- Research papers and open-source projects behind these ideas are listed in [`docs/prior-art.md`](prior-art.md).
- Engineering specifications start at [`docs/design/README.md`](design/README.md).
- Chronological repository history is documented in [`docs/history.md`](history.md).
