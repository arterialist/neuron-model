# PAULA: Predictive Adaptive Unsupervised Learning Agent

> **Empirical implementation of the ALERM framework**
>
> _Part of the Artificial Life Research Initiative._
>
> **Flagship Preprint (Web + PDF):** [al.arteriali.st/blog/paula-alerm](https://al.arteriali.st/blog/paula-alerm) · [paula-alerm.pdf](https://al.arteriali.st/blog/papers/paula-alerm.pdf)  
> **Foundational Papers:** [PAULA](https://al.arteriali.st/blog/paula-paper) · [ALERM](https://al.arteriali.st/blog/alerm-framework)

PAULA is a biologically inspired spiking neural network built to explore the **ALERM** framework (Architecture, Learning, Energy, Recall, Memory). It operates on continuous spike streams using local learning rules, adaptive timing delays, homeostatic firing, and sparse activity, with no backpropagation.

The goal is a single local neural substrate that processes temporal data, adapts to new tasks without replaying old datasets, and learns predictive models of its inputs without labels, all on ordinary local hardware.

![PAULA](paula_thumb.png)

## Key Capabilities

All experiments run without backpropagation, data augmentation, or replay buffers:

- **Temporal audio & event vision:** Reaches 88.5% on 20-class Spiking Heidelberg Digits (SHD), 44.6% on 35-class Spiking Speech Commands (2.53 spikes/neuron), and 96.2% on DVS N-MNIST (1.15 spikes/neuron).
- **Gain invariance:** Local divisive E–I shunting keeps accuracy strictly flat (0.0% drop) across 10x and 0.1x shifts in input amplitude.
- **Zero-replay & boundary-free continual learning:** Learns sequential tasks without storing past examples or task IDs (85.8% frozen / 84.4% live on 5-task DVS N-MNIST; 46.8% frozen / 45.7% live HLOP on 10-task SHD), including spiking LC–NE novelty consolidation across variable-length streams.
- **Label-free world models & cognitive maps:** Predicts future sensory spike streams (34%–53% error reduction, 0.937 time-reversal AUROC), binds audio and vision bidirectionally, solves unseen-digit recursive syntax (0.975 AUROC) and cue-free rule switching (0.886 AUROC), and runs single-clock hippocampal planning with 0%-data SWR sleep consolidation and zero-shot obstacle detours.

## Related Projects

- **[arterialist/active-inference](https://github.com/arterialist/active-inference)**: Sensorimotor simulations wiring PAULA into biological connectomes (*C. elegans* and zebrafish) inside MuJoCo physics.
- **[arterialist/live-c-elegans](https://github.com/arterialist/live-c-elegans)**: Live browser demo and connectome inspector streaming real-time *C. elegans* neural and body state ([jimmy.arteriali.st](https://jimmy.arteriali.st)).
- **[arterialist/living-hardware](https://github.com/arterialist/living-hardware)**: Real-time online spiking control and tactile reflex experiments on a low-cost desktop robot arm.

## Repository Structure

- `neuron/`: Core graph-based PAULA neuron implementation and ablation registry (with optional Rust acceleration in `rust/`).
- `frontier_lab/`: Temporal spiking network engine (`PAULASpikingLayer`, single-clock `PAULAConnectome`), native Rust streaming kernels (`paula_spiking_rs/`), continual learning, predictive world models, and multi-seed benchmark scripts (`exp*.py`).
- `formal/`: Cross-language specification and numerical parity suite (`verify_ports.py`) verifying Pure Python, Compiled Rust, and PyTorch equivalence.
- `interpretability/`: Mechanistic interpretability suite studying superposition, static-connectome engram bottlenecks, and causal delay/neuron ablation scaling on PAULA networks.
- `snn_classification_realtime/`: Activity recording, dataset tooling, and earlier image-classification pipeline.
- `cli/`: Interactive command-line interface and web visualizer (`cli/web_viz/`).
- `tests/`: Unit and parity test suite.
- `REPRODUCIBILITY.md`: Complete end-to-end reproduction guide for all benchmarks in the PAULA+ALERM preprint.

## Getting Started

```bash
git clone https://github.com/arterialist/neuron-model.git
cd neuron-model

# Install dependencies (including pytest) with uv (https://docs.astral.sh/uv/)
uv sync --extra dev

# Optional: build the native Rust streaming kernel (11.5x single-sample speedup)
bash frontier_lab/paula_spiking_rs/build.sh

# Optional: include interactive CLI and web visualizer extras
uv sync --all-extras
```

`uv sync` automatically compiles the core `neuron._paula_rust` extension when Rust/Cargo is available; set `PAULA_DISABLE_RUST=1` to run purely in Python.

### Running Tests & Paper Benchmarks

```bash
# Run the core spiking, Rust kernel, and cross-language parity test suites
uv run pytest tests/test_paula_spiking_network.py tests/test_paula_spiking_rs.py tests/test_rust_parity.py

# Run equal-spike Temporal XOR / Spike Order / Interval Discrimination (no external dataset needed)
uv run python frontier_lab/exp6a_paula_temporal_causality.py

# Run SHD speech recognition (SHD auto-downloads on first run; --mode full runs all 3 seeds)
uv run python frontier_lab/exp11a_resonant_hdp_paula_shd_ssc.py --mode val

# Run zero-replay continual learning (SHD, DVS N-MNIST, SSC-14)
uv run python frontier_lab/exp12b_hlop_sleep_continual_paula.py

# Run unified single-clock PAULAConnectome verification (LC-NE continual learning, syntax, hippocampal maps)
uv run python frontier_lab/exp19_unified_connectome_verification.py
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dataset setup and exact reproduction commands for every experiment and table in the preprint.

## Experimental Components

Some utilities in this repo are still evolving:

- **CLI & Web Viz** (`cli/`, `cli/web_viz/`): Interactive exploration of topologies, attractors, and live neuron state.
- **Pipeline** (`pipeline/`): Partial batch experiment runner; contributions welcome.
- **Modality Processor** (`modality_processor/`): Early multi-modal stub.

## Join the Journey

This started as a solo project, and there is far more to explore than one person can cover alone.

- **Researchers:** Test the model on new temporal or embodied tasks, try to break it, and inspect the scripts in `frontier_lab/`.
- **Developers:** Help improve tooling, visualizations, or ergonomics.
- **Theorists & curious minds:** Challenge the assumptions, open an issue, or start a discussion.

See the broader research program at [al.arteriali.st](https://al.arteriali.st).
