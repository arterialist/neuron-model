# PAULA: Predictive Adaptive Unsupervised Learning Agent

> **Empirical implementation of the ALERM framework**
>
> _Part of the Artificial Life Research Initiative._
>
> **PAULA and ALERM** · [al.arteriali.st/blog/paula-alerm](https://al.arteriali.st/blog/paula-alerm) · [paula-alerm.pdf](https://al.arteriali.st/blog/papers/paula-alerm.pdf) · [Source and results](https://al.arteriali.st/blog/papers/paula-alerm-arxiv.tar.gz)
> **Foundational Papers:** [PAULA](https://al.arteriali.st/blog/paula-paper) · [ALERM](https://al.arteriali.st/blog/alerm-framework)

PAULA is a biologically inspired spiking neural network built to explore the **ALERM** framework (Architecture, Learning, Energy, Recall, Memory). It operates on continuous spike streams using local learning rules, adaptive timing delays, homeostatic firing, and sparse activity, with no backpropagation.

The goal is a single local neural substrate that processes temporal data, adapts to new tasks without replaying old datasets, and learns predictive models of its inputs without labels, all on ordinary local hardware.

![PAULA](paula_thumb.png)

## Key Capabilities

The speech benchmark extends the original PAULA neuron. It keeps delayed inputs, leaky integration and refractory spiking. A three-factor update driven by input traces, threshold proximity and feedback replaces the original time window for choosing the sign of plasticity.

- **Speech and event vision.** On Spiking Heidelberg Digits (SHD), a trained readout over frozen random weights reaches 82.57%. Unlabeled pretraining raises this to 85.09% and supervised hidden updates with fixed delays to 87.18%. Separate networks reach 48.13% on SSC-35 and 66.32% on DVS128 Gesture.
- **Timing.** Adaptive delays give 86.87% in the matched two-thread comparison. Six PyTorch threads reproduce the archived 88.49% on the test machine. Floating-point rounding during pretraining changes later spike decisions. See the [retraining records](benchmarks/g0_replay.json) and [replication guide](REPRODUCIBILITY.md).
- **Cross-modal prediction.** Training on class-matched spoken and handwritten digits raises first-choice digit-class retrieval from 13.10% to 21.22%. Exact-image retrieval remains near chance.
- **Continual memory.** Without storing past examples, a protected readout on fixed hidden weights reaches 46.81% mean final accuracy across ten SHD tasks and 12.32% on the first task.

## Related Projects

- **[arterialist/active-inference](https://github.com/arterialist/active-inference)**: Sensorimotor simulations wiring PAULA into biological connectomes (*C. elegans* and zebrafish) inside MuJoCo physics.
- **[arterialist/live-c-elegans](https://github.com/arterialist/live-c-elegans)**: Live browser demo and connectome inspector streaming real-time *C. elegans* neural and body state ([jimmy.arteriali.st](https://jimmy.arteriali.st)).
- **[arterialist/living-hardware](https://github.com/arterialist/living-hardware)**: Real-time online spiking control and tactile reflex experiments on a low-cost desktop robot arm.

## Repository Structure

- `neuron/`: Core graph-based PAULA neuron implementation and ablation registry (with optional Rust acceleration in `rust/`).
- `benchmarks/`: Temporal spiking network engine (`PAULASpikingLayer`, single-clock `PAULAConnectome`), native Rust streaming kernels (`paula_spiking_rs/`), continual learning, predictive world models, and multi-seed benchmark scripts (`exp*.py`).
- `formal/`: Cross-language specification and numerical parity suite (`verify_ports.py`) verifying Pure Python, Compiled Rust, and PyTorch equivalence.
- `interpretability/`: Mechanistic interpretability suite studying superposition, static-connectome engram bottlenecks, and causal delay/neuron ablation scaling on PAULA networks.
- `snn_classification_realtime/`: Activity recording, dataset tooling, and earlier image-classification pipeline.
- `cli/`: Interactive command-line interface and web visualizer (`cli/web_viz/`).
- `tests/`: Unit and parity test suite.
- `REPRODUCIBILITY.md`: Setup, matched controls and links to the versioned experiment records.

## Getting Started

```bash
git clone https://github.com/arterialist/neuron-model.git
cd neuron-model

# Install dependencies (including pytest) with uv (https://docs.astral.sh/uv/)
uv sync --extra dev

# Optional: build the native Rust streaming kernel (11.5x single-sample speedup)
bash benchmarks/paula_spiking_rs/build.sh

# Optional: include interactive CLI and web visualizer extras
uv sync --all-extras
```

`uv sync` automatically compiles the core `neuron._paula_rust` extension when Rust/Cargo is available; set `PAULA_DISABLE_RUST=1` to run purely in Python.

### Running Tests & Paper Benchmarks

```bash
# Run the core spiking, Rust kernel, and cross-language parity test suites
uv run pytest tests/test_paula_spiking_network.py tests/test_paula_spiking_rs.py tests/test_rust_parity.py

# Run equal-spike Temporal XOR / Spike Order / Interval Discrimination (no external dataset needed)
uv run python -m benchmarks.exp6a_paula_temporal_causality

# Run SHD speech recognition (SHD auto-downloads on first run; --mode full runs all 3 seeds)
uv run python -m benchmarks.exp11a_resonant_hdp_paula_shd_ssc --mode val

# Run zero-replay continual learning (SHD, DVS N-MNIST, SSC-14)
uv run python -m benchmarks.exp12b_hlop_sleep_continual_paula

# Run unified single-clock PAULAConnectome verification (LC-NE continual learning, syntax, hippocampal maps)
uv run python -m benchmarks.exp19_unified_connectome_verification
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dataset setup, training commands and the guide to the archived experiments.

## Experimental Components

Some utilities in this repo are still evolving:

- **CLI & Web Viz** (`cli/`, `cli/web_viz/`): Interactive exploration of topologies, attractors, and live neuron state.
- **Pipeline** (`pipeline/`): Partial batch experiment runner; contributions welcome.
- **Modality Processor** (`modality_processor/`): Early multi-modal stub.

## Join the Journey

This started as a solo project, and there is far more to explore than one person can cover alone.

- **Researchers:** Test the model on new temporal or embodied tasks, try to break it, and inspect the scripts in `benchmarks/`.
- **Developers:** Help improve tooling, visualizations, or ergonomics.
- **Theorists & curious minds:** Challenge the assumptions, open an issue, or start a discussion.

See the broader research program at [al.arteriali.st](https://al.arteriali.st).
