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

Apache License 2.0


## 13. Future Enhancement – Kshetrian.AI Chatbot and Deployment

After completing the Kshetrion SLM development, training, evaluation and inference pipelines, the next major goal is to build **Kshetrian.AI**, a conversational AI application powered by the custom-trained Kshetrion SLM.

The objective is to provide a ChatGPT-like interaction experience through a web interface, supported by a custom inference engine, conversation context management and knowledge retrieval.

### 13.1 Target Deployment Architecture

The planned architecture separates the chatbot interface, backend, language model and deployment infrastructure.

```text
                         USER
                          |
                          v
                  Kshetrian.AI
                  Chat Interface
                     Streamlit
                          |
                          v
                   FastAPI Backend
                          |
                          v
                  Inference Pipeline
                          |
              +-----------+-----------+
              |           |           |
              v           v           v
         Tokenizer    Context      Generation
                      Manager       Engine
                          |           |
                          v           v
                    Conversation   KV Cache
                      History         |
                                      v
                              Kshetrion SLM
                              (15.15M Model)
                                      |
                                      v
                               Generated Response
                                      |
                                      v
                                User Interface


                   Deployment Infrastructure
                   -------------------------

                       GitHub Repository
                              |
                              v
                       GitHub Actions
                              |
                    +---------+---------+
                    |                   |
                    v                   v
               Automated Tests     Docker Build
                    |                   |
                    +---------+---------+
                              |
                              v
                       Docker Image
                              |
                              v
                      Docker Deployment
                              |
                              v
                    Docker Compose Runtime
                              |
                              v
                       Kshetrian.AI
```

### 13.2 Components We Will Build

| Component | Technology | Responsibility |
|---|---|---|
| Chat Interface | Streamlit | Browser-based conversational interface |
| Backend API | FastAPI | Handle requests and responses |
| Inference Engine | Python + PyTorch | Execute the trained SLM |
| Tokenizer | Custom Kshetrion Tokenizer | Convert text into tokens and back |
| Generation Engine | PyTorch | Autoregressive text generation |
| Context Manager | Python | Manage conversation history and context |
| KV Cache | PyTorch | Improve autoregressive generation efficiency |
| Knowledge Retrieval | RAG | Retrieve relevant external knowledge |
| Containerization | Docker | Package the application |
| Container Orchestration | Docker Compose | Run application services |
| CI/CD | GitHub Actions | Automate testing, building and deployment |

### 13.3 GitHub Actions CI/CD Workflows

We will use separate GitHub Actions workflows to maintain modularity and simplify maintenance.

Planned workflow structure:

```text
.github/
└── workflows/
    ├── ci.yml
    ├── tests.yml
    ├── model-validation.yml
    ├── docker-build.yml
    ├── docker-release.yml
    └── deployment.yml
```

**Workflow responsibilities:**

| Workflow | Responsibility |
|---|---|
| `ci.yml` | Validate source code, dependencies and project configuration |
| `tests.yml` | Execute unit, integration and numerical tests |
| `model-validation.yml` | Validate model architecture, checkpoint compatibility and inference |
| `docker-build.yml` | Build application Docker images |
| `docker-release.yml` | Publish approved Docker images to GitHub Container Registry (GHCR) |
| `deployment.yml` | Deploy approved application versions to the target environment |

GitHub Actions will automate software validation and delivery. Model training will remain a separate GPU-based process rather than running as part of ordinary CI/CD workflows.

### 13.4 How Deployment Will Work

The deployment process will follow these stages:

1. **Source Code Management:** Maintain application source code and configuration in the Kshetrion GitHub repository.
2. **Continuous Integration:** Trigger automated validation and tests whenever relevant changes are pushed.
3. **Docker Image Creation:** Build a Docker image containing the application and its runtime dependencies.
4. **Image Publishing:** Publish approved images to GitHub Container Registry.
5. **Deployment:** Retrieve the approved image and deploy it using Docker Compose.
6. **Application Startup:** Start the FastAPI backend and Streamlit frontend.
7. **Health Validation:** Verify application availability and inference service health.
8. **User Interaction:** Access Kshetrian.AI through a web browser.

**Deployment security:**

- Store credentials and deployment secrets in GitHub Actions Secrets.
- Never expose access tokens, passwords or private keys in workflow files.
- Use restricted deployment permissions.
- Use versioned Docker images.
- Validate images before deployment.

For deployment to a personal machine, a secure self-hosted GitHub Actions runner or another controlled deployment mechanism will be required. GitHub-hosted runners cannot directly start Docker containers on an offline personal computer.

### 13.5 Deployment Sequence

The planned implementation sequence is:

| Phase | Implementation | Objective |
|---|---|---|
| 1 | Complete Kshetrion SLM | Finalize architecture and core implementation |
| 2 | Training and Evaluation | Train and validate the custom model |
| 3 | Inference Engine | Enable text generation |
| 4 | FastAPI Backend | Expose model inference through APIs |
| 5 | Streamlit Chat Interface | Build the conversational user interface |
| 6 | Context Management | Support multi-turn conversations |
| 7 | KV Cache Integration | Improve generation efficiency |
| 8 | Knowledge Retrieval (RAG) | Integrate external knowledge sources |
| 9 | Docker Containerization | Package the application |
| 10 | Docker Compose | Configure application services |
| 11 | GitHub Actions CI/CD | Automate testing, building and releases |
| 12 | Deployment | Deploy and validate Kshetrian.AI |

### 13.6 Target User Experience

Kshetrian.AI will provide a conversational interface through which users can:

- Ask questions and receive AI-generated responses.
- Continue conversations with contextual awareness.
- Start and manage separate conversations.
- Access knowledge through retrieval integration.
- Interact with the custom-trained Kshetrion SLM.
- Access the application through a web browser.

### 13.7 Technology and Resource Strategy

The project will prioritize free and open-source technologies wherever practical.

| Area | Planned Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Backend | FastAPI |
| Frontend | Streamlit |
| Containerization | Docker |
| Orchestration | Docker Compose |
| CI/CD | GitHub Actions |
| Container Registry | GitHub Container Registry |
| Version Control | Git and GitHub |

The initial deployment target will be the local Docker environment, with the possibility of extending deployment to a remote server in the future.

**Note:** Kshetrian.AI is a future application built around Kshetrion SLM. It is not a replacement for the core SLM project or its independent machine-learning pipelines.









---

**Kshetrion SLM**

*Intelligence. Knowledge. Evolution.*
