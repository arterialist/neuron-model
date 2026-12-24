# PAULA + ALERM Reproducibility Guide

This guide accompanies [PAULA and ALERM: Local Learning, Cross-Modal Prediction, and Memory in Spiking Networks](https://al.arteriali.st/blog/paula-alerm). The [paper](https://al.arteriali.st/blog/papers/paula-alerm.pdf) and [source archive](https://al.arteriali.st/blog/papers/paula-alerm-arxiv.tar.gz) include the experiment revisions, per-seed records and verification scripts. Start with Appendix D and `anc/README.txt` for the exact historical protocols.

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
bash benchmarks/paula_spiking_rs/build.sh
```

This compiles `libpaula_spiking.dylib` (macOS), `libpaula_spiking.so` (Linux), or `paula_spiking.dll` (Windows) alongside `benchmarks/paula_spiking_rs/bridge.py`.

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

All datasets live under `data/` (gitignored) and binned caches are saved automatically under `benchmarks/cache/`.

| Dataset | Auto-Download? | Expected Location / Notes |
| --- | --- | --- |
| **Synthetic Temporal Tasks** (XOR, Spike Order, Interval) | Generated on the fly | No download required (`exp6a`). |
| **SHD** (20-class Spiking Heidelberg Digits) | **Yes** (`load_shd` auto-downloads from Zenke Lab) | `data/shd/shd_train.h5` & `data/shd/shd_test.h5` |
| **SSC** (35-class Spiking Speech Commands) | **Yes** (`load_ssc` streams, bins & cleans temp `.h5` files) | Cached directly into `benchmarks/cache/ssc_*.npz` |
| **MNIST** (for Audio-Visual cross-modal pairing) | **Yes** (`load_av_digits` falls back to `torchvision.datasets.MNIST`) | `data/mnist/raw/` or `data/MNIST/raw/` |
| **Real DVS N-MNIST** (ATIS `.bin` recordings) | Manual download (Mendeley / Garrick Orchard archive) | Extract `Test.zip` so digit folders `0/`..`9/` sit at `data/nmnist/NMNIST/Test/<digit>/*.bin` |

> **CPU thread tip:** On multi-core CPUs, setting `OMP_NUM_THREADS=2` avoids OpenMP oversubscription when running multi-seed CPU experiments.

---

## 4. Reproducing Preprint Results

### Matched SHD comparison

[Suite D](benchmarks/exp_deepreview_controls.json) compares five conditions at two PyTorch threads. Keep the thread count fixed when comparing delays. The adaptive condition reaches 86.87%. Six threads reconstructed the 88.49% mean from Experiment 11A on an Apple M3 Pro. The historical driver inherited the environment's thread count and did not log its value. [The full replays](benchmarks/g0_replay.json) matched the correct clip counts and final training spike means at all three seeds. Changing the evaluation batch size from 64 to 128 changed no predictions.

For a single run from this repository root, use the native CPU kernel. The script verifies the cached arrays before training. This example writes to a new file.

```bash
uv sync --frozen --python 3.13
bash benchmarks/paula_spiking_rs/build.sh
uv run python -c 'from benchmarks.data_loaders import load_shd; load_shd(n_bins=80, n_channels=140, max_time=1.0)'
uv run python -m benchmarks.g0_replay --threads 2 --seed 11 > g0-11-2.json
```

Use seeds 11, 23 and 44. For the historical package, the mixed-revision diagnostic and all six retrainings, follow the G0 section of the archive README. The [spike test](benchmarks/g0_spikes.py) isolates the local mean square during the first 64 pretraining batches. The [control driver](benchmarks/eval_deepreview_controls.py) also needs the SSC and Gesture caches and overwrites its output, so run it in a separate checkout.

### Historical benchmark scripts

The index below uses the older section numbering and includes companion experiments. Use Appendix D of the current PDF to match results to code versions. Some configurations use augmentation or synthetic reactivation.

| Paper Section / Capability | Script Command | Output Record (`benchmarks/results/`) |
| --- | --- | --- |
| **Sec. 4:** Equal-spike Temporal XOR, Spike Order & Interval ($B=1$) | `uv run python -m benchmarks.exp6a_paula_temporal_causality` | `exp6a_paula_temporal_causality.json` |
| **Sec. 4:** SHD baseline ladder, gain scaling & divisive E-I shunting | `uv run python -m benchmarks.exp6b_true_paula_shd` | `exp6b_true_paula_shd.json` |
| **Sec. 4:** 2-layer multi-scale depth, direct apical credit & DVS N-MNIST shunting | `uv run python -m benchmarks.exp7a_deep_paula_shd_nmnist` | `exp7a_deep_paula_shd_nmnist.json` |
| **Sec. 4:** 2-branch parallel dendrites on SHD ($T=80/100$) & 35-class SSC | `uv run python -m benchmarks.exp8a_dendritic_paula_shd_ssc` | `exp8a_dendritic_paula_shd_ssc.json` |
| **Sec. 4:** 0%-label spike-calibrated HDP-LPL vs. legacy LPL burst collapse | `uv run python -m benchmarks.exp10b_homeostatic_lpl_csdp` | `exp10b_homeostatic_lpl_csdp.json` |
| **Sec. 4:** Resonant AdLIF & 2-layer RetroNorm on SHD & 35-class SSC | `uv run python -m benchmarks.exp11a_resonant_hdp_paula_shd_ssc --mode full` | `exp11a_frontier_paula_shd_ssc.json` |
| **Sec. 4:** Weight-transport-free Kolen-Pollack (KP) feedback & strict $B=1$ SHD | `uv run python -m benchmarks.exp12a_kp_resonant_paula_shd_ssc`<br>`uv run python -m benchmarks.exp13a_homeo_kp_and_b1_streaming_shd_ssc`<br>`uv run python -m benchmarks.exp14a_kp_synaptic_scaling_val_check` | `exp12a_*.json`, `exp13a_*.json`, `exp14a_*.json` |
| **Sec. 5:** Zero-replay live-hidden continual learning (neuron consolidation, disjoint recruitment, HLOP, wake-sleep) | `uv run python -m benchmarks.exp9b_live_hidden_continual_paula`<br>`uv run python -m benchmarks.exp10d_disjoint_assembly_continual`<br>`uv run python -m benchmarks.exp11b_sleep_replay_continual_paula`<br>`uv run python -m benchmarks.exp12b_hlop_sleep_continual_paula` | `exp9b_*.json`, `exp10d_*.json`, `exp11b_*.json`, `exp12b_*.json` |
| **Sec. 5 & 6.4:** Unified single-clock `PAULAConnectome` (boundary-free LC-NE STC continual learning, syntax, hippocampal CA3 maps, SWR sleep & Tolman detours) | `uv run python -m benchmarks.exp19_unified_connectome_verification` | `exp19_unified_connectome_verification.json` |
| **Sec. 6.1:** Readout-free hierarchical auditory world model, delay lesions & grammar boundary | `uv run python -m benchmarks.exp6c_alerm_intrinsic_substrate`<br>`uv run python -m benchmarks.exp7c_hierarchical_alerm_world_model`<br>`uv run python -m benchmarks.exp8c_compositional_alerm_world_model`<br>`uv run python -m benchmarks.exp9c_apical_pc_double_dissociation` | `exp6c_*.json`, `exp7c_*.json`, `exp8c_*.json`, `exp9c_*.json` |
| **Sec. 6.2:** Readout-free bidirectional cross-modal audio-visual binding (bipolar NMDA hub) | `uv run python -m benchmarks.exp8d_bidirectional_crossmodal_alerm`<br>`uv run python -m benchmarks.exp9d_contrastive_lpl_crossmodal` | `exp8d_*.json`, `exp9d_contrastive_lpl_crossmodal.json` |
| **Sec. 6.3:** Binary-spiking zero-shot unseen-digit syntax (`ABA/ABB`, `ABBA/ABAB`, `ABCD`), 6-way lesions & cue-free ACC-PFC rule switching | `uv run python -m benchmarks.exp14c_zero_label_spiking_stage3` | `exp14c_zero_label_spiking_stage3.json` |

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
