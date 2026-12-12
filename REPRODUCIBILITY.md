# PAULA + ALERM Reproducibility Guide

This guide documents how to set up a clean environment, obtain datasets, build optional native Rust kernels, run the unit and parity test suite, and reproduce every benchmark reported in **PAULA and ALERM: A Local Spiking Substrate for Temporal Computation, Continual Memory, and Cognitive Maps** ([Web Edition](https://al.arteriali.st/blog/paula-alerm) · [PDF](https://al.arteriali.st/blog/papers/paula-alerm.pdf)).

All benchmark scripts write fresh JSON records into `frontier_lab/results/` (gitignored locally; the repository tracks code only).

---

## 1. Environment Setup

Requires **Python >= 3.11** and [uv](https://docs.astral.sh/uv/) (plus optional `rustc` / Cargo for native Rust acceleration).

```bash
git clone https://github.com/arterialist/neuron-model.git
cd neuron-model

# Install all Python dependencies + pytest
uv sync --extra dev
```

### Optional: Native Rust Streaming Kernel (`11.5x` Single-Sample Speedup)

Core spiking layers run natively in PyTorch on CPU or GPU out of the box. To enable the native Rust single-sample streaming kernel used in strict `B=1` experiments and `test_paula_spiking_rs.py`:

```bash
bash frontier_lab/paula_spiking_rs/build.sh
```

This compiles `libpaula_spiking.dylib` (macOS), `libpaula_spiking.so` (Linux), or `paula_spiking.dll` (Windows) alongside `frontier_lab/paula_spiking_rs/bridge.py`.

---

## 2. Verification Test Suite

Run all core spiking, Rust kernel, and Python-vs-Rust parity tests in a single command (no external datasets required):

```bash
uv run pytest tests/test_paula_spiking_network.py tests/test_paula_spiking_rs.py tests/test_rust_parity.py
```

To verify tick-by-tick numerical parity across Pure Python, Compiled Rust, PyTorch `PAULASpikingLayer`, and single-clock `PAULAConnectome`:

```bash
uv run python formal/verify_ports.py
```

---

## 3. Datasets

All datasets live under `data/` (gitignored) and binned caches are saved automatically under `frontier_lab/cache/`.

| Dataset | Auto-Download? | Expected Location / Notes |
| --- | --- | --- |
| **Synthetic Temporal Tasks** (XOR, Spike Order, Interval) | Generated on the fly | No download required (`exp6a`). |
| **SHD** (20-class Spiking Heidelberg Digits) | **Yes** (`load_shd` auto-downloads from Zenke Lab) | `data/shd/shd_train.h5` & `data/shd/shd_test.h5` |
| **SSC** (35-class Spiking Speech Commands) | **Yes** (`load_ssc` streams, bins & cleans temp `.h5` files) | Cached directly into `frontier_lab/cache/ssc_*.npz` |
| **MNIST** (for Audio-Visual cross-modal pairing) | **Yes** (`load_av_digits` falls back to `torchvision.datasets.MNIST`) | `data/mnist/raw/` or `data/MNIST/raw/` |
| **Real DVS N-MNIST** (ATIS `.bin` recordings) | Manual download (Mendeley / Garrick Orchard archive) | Extract `Test.zip` so digit folders `0/`..`9/` sit at `data/nmnist/NMNIST/Test/<digit>/*.bin` |

> **CPU thread tip:** On multi-core CPUs, setting `OMP_NUM_THREADS=2` avoids OpenMP oversubscription when running multi-seed CPU experiments.

---

## 4. Reproducing Preprint Results

Every row below maps a section/table of `paula-alerm.pdf` directly to its script in `frontier_lab/`. All multi-seed benchmarks use fixed seeds (`11, 23, 44` for 3-seed runs; `11, 23` for 2-seed SSC runs), 0% backpropagation, 0% data augmentation, and 0% replay buffers.

| Paper Section / Capability | Script Command | Output Record (`frontier_lab/results/`) |
| --- | --- | --- |
| **Sec. 4:** Equal-spike Temporal XOR, Spike Order & Interval ($B=1$) | `uv run python frontier_lab/exp6a_paula_temporal_causality.py` | `exp6a_paula_temporal_causality.json` |
| **Sec. 4:** SHD baseline ladder, gain scaling & divisive E-I shunting | `uv run python frontier_lab/exp6b_true_paula_shd.py` | `exp6b_true_paula_shd.json` |
| **Sec. 4:** 2-layer multi-scale depth, direct apical credit & DVS N-MNIST shunting | `uv run python frontier_lab/exp7a_deep_paula_shd_nmnist.py` | `exp7a_deep_paula_shd_nmnist.json` |
| **Sec. 4:** 2-branch parallel dendrites on SHD ($T=80/100$) & 35-class SSC | `uv run python frontier_lab/exp8a_dendritic_paula_shd_ssc.py` | `exp8a_dendritic_paula_shd_ssc.json` |
| **Sec. 4:** 0%-label spike-calibrated HDP-LPL vs. legacy LPL burst collapse | `uv run python frontier_lab/exp10b_homeostatic_lpl_csdp.py` | `exp10b_homeostatic_lpl_csdp.json` |
| **Sec. 4:** Resonant AdLIF & 2-layer RetroNorm on SHD & 35-class SSC | `uv run python frontier_lab/exp11a_resonant_hdp_paula_shd_ssc.py --mode full` | `exp11a_frontier_paula_shd_ssc.json` |
| **Sec. 4:** Weight-transport-free Kolen-Pollack (KP) feedback & strict $B=1$ SHD | `uv run python frontier_lab/exp12a_kp_resonant_paula_shd_ssc.py`<br>`uv run python frontier_lab/exp13a_homeo_kp_and_b1_streaming_shd_ssc.py`<br>`uv run python frontier_lab/exp14a_kp_synaptic_scaling_val_check.py` | `exp12a_*.json`, `exp13a_*.json`, `exp14a_*.json` |
| **Sec. 5:** Zero-replay live-hidden continual learning (neuron consolidation, disjoint recruitment, HLOP, wake-sleep) | `uv run python frontier_lab/exp9b_live_hidden_continual_paula.py`<br>`uv run python frontier_lab/exp10d_disjoint_assembly_continual.py`<br>`uv run python frontier_lab/exp11b_sleep_replay_continual_paula.py`<br>`uv run python frontier_lab/exp12b_hlop_sleep_continual_paula.py` | `exp9b_*.json`, `exp10d_*.json`, `exp11b_*.json`, `exp12b_*.json` |
| **Sec. 5 & 6.4:** Unified single-clock `PAULAConnectome` (boundary-free LC-NE STC continual learning, syntax, hippocampal CA3 maps, SWR sleep & Tolman detours) | `uv run python frontier_lab/exp19_unified_connectome_verification.py` | `exp19_unified_connectome_verification.json` |
| **Sec. 6.1:** Readout-free hierarchical auditory world model, delay lesions & grammar boundary | `uv run python frontier_lab/exp6c_alerm_intrinsic_substrate.py`<br>`uv run python frontier_lab/exp7c_hierarchical_alerm_world_model.py`<br>`uv run python frontier_lab/exp8c_compositional_alerm_world_model.py`<br>`uv run python frontier_lab/exp9c_apical_pc_double_dissociation.py` | `exp6c_*.json`, `exp7c_*.json`, `exp8c_*.json`, `exp9c_*.json` |
| **Sec. 6.2:** Readout-free bidirectional cross-modal audio-visual binding (bipolar NMDA hub) | `uv run python frontier_lab/exp8d_bidirectional_crossmodal_alerm.py`<br>`uv run python frontier_lab/exp9d_contrastive_lpl_crossmodal.py` | `exp8d_*.json`, `exp9d_contrastive_lpl_crossmodal.json` |
| **Sec. 6.3:** Binary-spiking zero-shot unseen-digit syntax (`ABA/ABB`, `ABBA/ABAB`, `ABCD`), 6-way lesions & cue-free ACC-PFC rule switching | `uv run python frontier_lab/exp14c_zero_label_spiking_stage3.py` | `exp14c_zero_label_spiking_stage3.json` |

---

## 5. Legacy Static-Image Pipeline (`snn_classification_realtime/`)

Earlier static-image recording and readout tooling remains available in `snn_classification_realtime/` and `configs/`:

```bash
# Build a network topology from YAML
uv run python build_network.py --config configs/paula_mnist_v1.yaml --output-dir networks --name paula_mnist

# Record spiking activity dataset
uv run python -m snn_classification_realtime.build_activity_dataset \
  --network-path networks/paula_mnist.json \
  --dataset-name mnist \
  --output-dir activity_datasets \
  --ticks-per-image 50 \
  --images-per-label 100
```
