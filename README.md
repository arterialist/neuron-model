# PAULA: Predictive Adaptive Unsupervised Learning Agent

> **Empirical Validation of the ALERM Framework**
>
> _Part of the Artificial Life Research Initiative._
>
> 📄 **PAULA Paper:** [PAULA: A Computational Substrate for Self-Organizing Biologically-Plausible AI](https://al.arteriali.st/blog/paula-paper)  
> 📄 **ALERM Framework:** [The ALERM Framework: A Unified Theory of Biological Intelligence](https://al.arteriali.st/blog/alerm-framework)

This repository contains the implementation of **PAULA** (Predictive Adaptive Unsupervised Learning Agent)—a radically different approach to neural network modeling. It serves as the empirical validation for the **ALERM** (Architecture, Learning, Energy, Recall, Memory) mathematical framework. Unlike traditional deep learning (backpropagation, dense matrices), PAULA uses purely local learning rules, extreme sparsity, and temporal/spiking dynamics. It achieves **86.8% MNIST** accuracy using only Hebbian and STDP learning — no backpropagation, no gradient descent. Convolutional extensions reach **96.55% MNIST** and **87.1% FashionMNIST** on unoptimized first runs; grayscale and colored CIFAR-10 reaches ~50%.

![PAULA](paula_thumb.png)

## Projects Using PAULA

- **[arterialist/active-inference](https://github.com/arterialist/active-inference)** — Active inference sensorimotor simulations: organisms wired from biological connectomes (C. elegans, 302 neurons) and embodied in MuJoCo physics; PAULA's prediction error drives both perception and action.
- **[arterialist/live-c-elegans](https://github.com/arterialist/live-c-elegans)** — Live C. elegans WebSocket demo and virtual lab: streams real-time PAULA + MuJoCo simulation state to a browser canvas and a React connectome inspector.

---

## What This Repository Contains

### Core Implementation

- **Neuron model** (`neuron/`, `rust/`): Graph-based neurons with vector communication, adaptive plasticity, and temporal dynamics, accelerated transparently by a Rust PyO3 extension (`rust/`, built as `neuron._paula_rust`; set `PAULA_DISABLE_RUST=1` to force the pure-Python engine)
- **Network builder** (`build_network.py`, `snn_classification_realtime/network_builder_direct.py`): Build sparse conv + dense architectures from YAML configs
- **Activity pipeline** (`snn_classification_realtime/`): Record network dynamics into compact lossless `.pact` (or legacy `.h5`) datasets (`--storage-format`, `--storage-dtype`), extract/scale features into byte-shuffled `zstd` `.pdat` (or `.pt.gz`) tensors, train SNN readout classifiers, and run real-time evaluation

### Virtual Laboratory

- **Interactive CLI** (`cli/`): Command-line interface for direct experimentation
- **Web visualization** (`cli/web_viz/`): FastAPI + React/Vite canvas UI for real-time networks, dynamics, clustering, labelled stimulus analysis, and per-neuron inspection
- **Interactive training** (`interactive_training.py`): Build networks interactively and explore topologies

### Experimental Platform

- **Pipeline** (`pipeline/`): Batch experiment runner (partially functional)
- **Ablation testing** (`neuron/ablation_registry.py`): Isolate ALERM components for empirical study

---

## For Researchers: Paper → Code Entrypoints

If you are coming from the ALERM/PAULA papers, this repo contains the codebase used for the empirical studies. High-level mapping:

| ALERM Concept                     | Where to Look                                                                            |
| --------------------------------- | ---------------------------------------------------------------------------------------- |
| **Architecture (A) ↔ Memory (M)** | `build_network.py`, `snn_classification_realtime/network_builder_direct.py`, `networks/` |
| **Learning & Plasticity (L)**     | `neuron/neuron.py`, `neuron/ablation_registry.py`                                        |
| **Energy (E) ↔ Recall (R)**       | `snn_classification_realtime/realtime_classifier/evaluation.py`, `evals/`                |

To reproduce the reported MNIST results or run ablations, see the **[Reproducibility Guide](REPRODUCIBILITY.md)**.

---

## Getting Started

```bash
git clone https://github.com/arterialist/neuron-model.git
cd neuron-model

# Install dependencies with uv (https://docs.astral.sh/uv/)
# Builds the Rust core (`rust/`) automatically via maturin (requires Rust/Cargo):
uv sync
# Interactive CLI, web visualization, optional viz tooling, and debugger:
uv sync --all-extras
```

> **Note:** Set `PAULA_DISABLE_RUST=1` to bypass the Rust engine and fall back to pure Python (also automatic when custom Python `Neuron` subclasses such as `GradedNeuron` are used). Legacy `.h5`, `.pt.gz`, and `.pt` datasets remain fully readable alongside `.pact` and `.pdat` (convert existing HDF5 recordings with `python -m snn_classification_realtime.convert_activity_dataset`).

### Rust Core Performance Highlights (Apple Silicon)

- **Simulation (`run_tick` / `run_ticks_record`)**: **19–61×** faster per tick (`run_tick`) and **94–382×** faster in batch-recorded rollouts (`run_ticks_record`) across saved MNIST/CIFAR-10 topologies (`144–1521` neurons), **4.1–25.6×** faster JSON network loading, and **6.0×** end-to-end speedup on the 302-neuron *C. elegans* PAULA + graded-release connectome loop.
- **Activity recording & preparation (`.pact` / `.pdat`)**: Up to **596×** faster multi-threaded simulation + recording (`simulate_batch_to_pact`), **4.4×** lossless `float32` compression vs raw `3×f32` (**12.1×** with `--storage-dtype float16`, vs `1.5–2.7×` for HDF5), and **12–13×** faster feature extraction/preparation with up to **29.9×** faster dataset loading.

**Quick exploration:**

```bash
# Launch interactive CLI
python cli/neuron_cli.py

# Start the real-time FastAPI + React web viz from the CLI
# Use WEBVIZ_PORT=<port> if 5555 is already occupied.
# At the CLI prompt, enter: web_viz

# Build a network from YAML and run the full pipeline
# See REPRODUCIBILITY.md for step-by-step instructions
```

---

## Legacy & Experimental Components

This repository evolved rapidly. Some tools are useful but **unstable/experimental**:

- **CLI & Web Viz** (`cli/`, `cli/web_viz/`): Interactive tools for exploring topologies, attractor dynamics, live K-means clustering, labelled stimulus analysis, and synaptic/neuron detail views
- **Pipeline** (`pipeline/`): Half-functional batch runner; contributions welcome
- **Modality Processor** (`modality_processor/`): Untested stub for multi-modal input; not part of core validation

---

## Join the Journey

Here's the truth: this started as a one-man obsession, but it's grown into something bigger than what I can do alone. I've spent countless hours developing the theoretical foundations and turning abstract ideas into working models—but the really exciting discoveries, the ones that could change how we think about intelligence, will come from all of us working together.

If you're reading this and feeling that spark of curiosity, that's exactly what I was hoping for.

### How You Can Help

I'm looking for fellow travelers on this journey:

**If you're a researcher:** Run experiments I haven't thought of. Push the model to its limits. Find the edge cases that reveal new insights. See `REPRODUCIBILITY.md` for guidance on reproducible experiments.

**If you're a developer:** Help make this tool more powerful. There are performance optimizations waiting to be discovered, visualizations that could reveal hidden patterns, interfaces that could make exploration more intuitive.

**If you're curious:** Ask questions. Report what seems broken. Tell me what doesn't make sense. Some of my best insights have come from questions that seemed "obvious."

**If you're a theorist:** Challenge the foundations. Propose new experiments. Help me understand what this model is really telling us about intelligence.

- Found something broken? Open an issue. I want to know.
- Have an idea for an experiment? Start a discussion. Let's design it together.
- Built something cool? Share it. Show me what you discovered.
- See the bigger picture: [al.arteriali.st](https://al.arteriali.st)
