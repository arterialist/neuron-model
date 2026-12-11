# PAULA: Predictive Adaptive Unsupervised Learning Agent

> **Empirical implementation of the ALERM framework**
>
> _Part of the Artificial Life Research Initiative._
>
> **PAULA Paper:** [al.arteriali.st/blog/paula-paper](https://al.arteriali.st/blog/paula-paper)  
> **ALERM Framework:** [al.arteriali.st/blog/alerm-framework](https://al.arteriali.st/blog/alerm-framework)

PAULA is a biologically inspired spiking neural network built to explore the **ALERM** framework (Architecture, Learning, Energy, Recall, Memory). It operates on continuous spike streams using local learning rules, adaptive timing delays, homeostatic firing, and sparse activity, with no backpropagation.

The goal is a single local neural substrate that processes temporal data, adapts to new tasks without replaying old datasets, and learns predictive models of its inputs without labels, all on ordinary local hardware.

![PAULA](paula_thumb.png)

## Key Capabilities

All experiments run without backpropagation, data augmentation, or replay buffers:

- **Temporal audio & event vision:** Reaches 88.5% on 20-class Spiking Heidelberg Digits (SHD), 44.6% on 35-class Spiking Speech Commands, and 96.2% on DVS N-MNIST while firing only a few spikes per neuron.
- **Gain invariance:** Local divisive inhibition keeps accuracy stable across 10x and 0.1x shifts in input amplitude.
- **Zero-replay continual learning:** Learns sequential tasks without storing past examples or task IDs (85.8% across 5-task DVS N-MNIST; 45.7% across 10-task SHD).
- **Label-free world modeling:** Predicts future sensory spike streams and learns cross-modal audio-visual associations purely from local prediction error, with no classifier or labels.

## Related Projects

- **[arterialist/active-inference](https://github.com/arterialist/active-inference)**: Sensorimotor simulations wiring PAULA into biological connectomes (*C. elegans* and zebrafish) inside MuJoCo physics.
- **[arterialist/live-c-elegans](https://github.com/arterialist/live-c-elegans)**: Live browser demo and connectome inspector streaming real-time *C. elegans* neural and body state ([jimmy.arteriali.st](https://jimmy.arteriali.st)).
- **[arterialist/living-hardware](https://github.com/arterialist/living-hardware)**: Real-time online spiking control and tactile reflex experiments on a low-cost desktop robot arm.

## Repository Structure

- `neuron/`: Core graph-based PAULA neuron implementation and ablation registry (with optional Rust acceleration in `rust/`).
- `frontier_lab/`: Temporal spiking network engine (`PAULASpikingLayer`, single-clock `PAULAConnectome`), continual learning, predictive world models, and multi-seed benchmark scripts (`exp*.py`).
- `formal/`: Machine-checked Lean 4 formal specification (`Paula.Spec`, `Paula.Connectome`, 40 theorems, zero `sorryAx`) and live 15-check cross-language differential conformance harness (`verify_ports.py`) verifying Pure Python, Compiled Rust, and PyTorch parity.
- `interpretability/`: Mechanistic interpretability suite studying superposition, static-connectome engram bottlenecks, and causal delay/neuron ablation scaling on PAULA networks.
- `snn_classification_realtime/`: Activity recording, dataset tooling, and earlier image-classification pipeline.
- `cli/`: Interactive command-line interface and web visualizer (`cli/web_viz/`).
- `tests/`: Unit and parity test suite.
- `REPRODUCIBILITY.md`: Notes for reproducing earlier experiments.

## Getting Started

```bash
git clone https://github.com/arterialist/neuron-model.git
cd neuron-model

# Install dependencies with uv (https://docs.astral.sh/uv/)
uv sync

# Optional: include interactive CLI, web visualizer, and dev tools
uv sync --all-extras
```

`uv sync` automatically compiles the optional native extension when Rust/Cargo is available; set `PAULA_DISABLE_RUST=1` to run purely in Python.

### Running Tests & Experiments

```bash
# Run the core spiking test suite
uv run pytest tests/test_paula_spiking_network.py

# Run an SHD benchmark (use --mode full for the full 3-seed test)
uv run python frontier_lab/exp11a_resonant_hdp_paula_shd_ssc.py --mode val

# Run zero-replay continual learning (SHD, DVS N-MNIST, SSC)
uv run python frontier_lab/exp12b_hlop_sleep_continual_paula.py

# Launch the interactive CLI (enter `web_viz` at the prompt for the browser UI)
uv run python cli/neuron_cli.py
```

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
