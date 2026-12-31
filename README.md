# Kshetrion SLM

### Intelligence. Knowledge. Evolution.

**Kshetrion SLM** is an experimental Small Language Model (SLM) project focused on building a language model from the ground up using a modular, scalable and independently maintainable architecture.

The project emphasizes numerical correctness, model quality, reproducibility, efficient resource utilization and long-term extensibility.

> **Project status:** Active development. The initial model architecture and foundational components are being developed and validated incrementally.

---

## 1. Project Vision

The goal of Kshetrion SLM is to develop a custom language model with independently managed development pipelines.

The project is designed to support:

- From-scratch language model development.
- General language understanding and text generation.
- Independent pretraining and instruction fine-tuning.
- Model alignment and evaluation.
- Performance and memory optimization.
- Inference and context-aware generation.
- Controlled continuous learning.

The initial development focuses on building a reliable language-model foundation before expanding its capabilities.

## 2. Model Architecture

Kshetrion SLM Version 1 uses a **Decoder-Only Transformer architecture**.

| Component | Configuration |
|---|---:|
| Model parameters | Approximately 15.15M |
| Vocabulary size | 8,192 |
| Hidden dimension | 384 |
| Transformer layers | 8 |
| Attention heads | 6 |
| Key-value heads | 2 |
| Attention mechanism | Grouped Query Attention (GQA) |
| Head dimension | 64 |
| Feed-forward network | SwiGLU |
| Intermediate dimension | 960 |
| Normalization | RMSNorm |
| Positional encoding | RoPE |
| Embeddings | Tied input/output |
| Initial context length | 512 tokens |
| Bias | Disabled by default |

### Architecture highlights

- **Grouped Query Attention:** Reduces key-value projection and cache requirements compared with standard multi-head attention.
- **RMSNorm:** Provides normalization with controlled numerical behavior.
- **RoPE:** Supports position-aware attention.
- **SwiGLU:** Provides a gated feed-forward network.
- **Tied embeddings:** Shares input embedding and output projection weights.

The initial context length will be validated before progressively exploring longer contexts.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main development language |
| PyTorch | Model implementation and training |
| CUDA | GPU acceleration |
| Hugging Face Tokenizers | BPE tokenizer |
| NumPy | Numerical and data operations |
| C++ / CUDA | Future optimization of profiled bottlenecks |

The development approach uses Python and PyTorch as the primary implementation foundation. Lower-level optimization will be considered only when profiling demonstrates a meaningful bottleneck.

## 4. Project Structure

```text
Kshetrion/
├── configs/
│   ├── __init__.py
│   ├── model_config.py
│   └── training_config.py
│
├── model/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── rms_norm.py
│   ├── rope.py
│   ├── attention.py
│   ├── feed_forward.py
│   ├── transformer_block.py
│   └── model.py
│
├── tokenizer/
│   ├── __init__.py
│   ├── tokenizer.py
│   └── train_tokenizer.py
│
├── data/
│   ├── __init__.py
│   ├── memmap_dataset.py
│   └── prepare_dataset.py
│
├── pipelines/
│   ├── pretraining/
│   ├── fine_tuning/
│   ├── alignment/
│   ├── evaluation/
│   ├── optimization/
│   ├── inference/
│   └── continuous_learning/
│
├── training/
│   ├── __init__.py
│   ├── trainer.py
│   ├── checkpoint.py
│   ├── scheduler.py
│   └── metrics.py
│
├── utils/
│   ├── logging_utils.py
│   └── seed.py
│
├── tests/
│
├── data_storage/
│   ├── raw/
│   ├── processed/
│   └── tokenized/
│
├── checkpoints/
├── logs/
├── notebooks/
│
├── requirements.txt
└── main.py
```

## 5. Independent Development Pipelines

Each pipeline has a separate responsibility.

| Pipeline | Responsibility |
|---|---|
| Pretraining | Learn language patterns from training data |
| Fine-tuning | Adapt the pretrained model to instructions and tasks |
| Alignment | Improve response behavior and consistency |
| Evaluation | Measure model quality and reliability |
| Optimization | Improve memory and computational efficiency |
| Inference | Generate responses using trained model weights |
| Continuous Learning | Support controlled recurring learning workflows |

This separation is intended to make future development easier to test, debug and scale.

## 6. Development Principles

Kshetrion follows these engineering principles:

1. **Correctness first:** Numerical correctness and model quality take priority over small performance improvements.
2. **Modular architecture:** Each component has a clear responsibility.
3. **Reproducibility:** Training should support controlled seeds, configurations and checkpoints.
4. **Debuggability:** Errors should be logged with useful diagnostic information.
5. **Scalability:** Components should be independently extensible.
6. **Validation:** Components should be tested before integration.
7. **Performance:** Optimize only after correctness and profiling.

## 7. Development Roadmap

| Phase | Development area | Status |
|---|---|---|
| 1 | Project foundation and configuration | In progress |
| 2 | Core Transformer architecture | In progress |
| 3 | Tokenizer implementation | Foundation developed |
| 4 | Dataset preparation and loading | Foundation developed |
| 5 | Training infrastructure | Foundation developed |
| 6 | Pretraining pipeline | Planned |
| 7 | Fine-tuning and alignment | Planned |
| 8 | Evaluation and benchmarking | Planned |
| 9 | Inference and context management | Planned |
| 10 | Optimization | Planned |
| 11 | Continuous learning | Planned |

*Status describes development progress, not production readiness. Components still require integration and testing.*

## 8. Hardware and Resource Considerations

The initial model is designed around a 15M-parameter target.

Development considers:

- Limited GPU VRAM.
- CPU and GPU memory management.
- Mixed-precision training where numerically appropriate.
- Gradient accumulation.
- Checkpoint-based recovery.
- Efficient dataset loading.

The model architecture and parameter target remain fixed for Version 1.

## 9. Installation

### Prerequisites

- Python 3.11
- NVIDIA GPU with compatible CUDA-enabled PyTorch, or CPU execution where supported.
- Git

### Clone the repository

```bash
git clone https://github.com/Adarshamh/Kshetrion.AI.git

cd Kshetrion.AI
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

**Note:** Installation instructions describe the intended setup workflow. End-to-end execution will be documented after dependency and pipeline integration has been validated.

## 10. Testing and Validation

Testing is an essential part of development.

Planned validation includes:

- Model parameter-count verification.
- Tensor shape and dimension validation.
- Forward and backward propagation.
- Numerical stability checks.
- Attention masking and GQA validation.
- KV-cache versus uncached generation consistency.
- Dataset and tokenizer validation.
- Checkpoint save and restore.
- Training reproducibility.
- Evaluation and regression testing.

## 11. Future Direction

Future development will focus on:

- Building a reliable language knowledge foundation.
- Improving context-aware generation.
- Integrating retrieval-augmented generation (RAG).
- Supporting longer context windows.
- Improving instruction-following capabilities.
- Developing controlled continuous-learning workflows.
- Exploring optimized C++ and CUDA implementations.

These are development objectives, not claims of currently available functionality.

## 12. License

License information will be added after the project's licensing terms are finalized.

---

**Kshetrion SLM**

*Intelligence. Knowledge. Evolution.*
