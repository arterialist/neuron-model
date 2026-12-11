# Mechanistic Interpretability (`interpretability/`)

Investigating mechanistic interpretability, engram localization, superposition geometry, and real-time causal steerability of **PAULA+ALERM spiking brains** (`frontier_lab/paula_spiking_network.py`).

## Scientific Discipline
- **Causal verification:** Every interpretability finding is tested with causal ablation and steering interventions on held-out unseen speakers/trials against norm-matched and size-matched random controls.
- **Discovery vs. Evaluation split:** All engram/circuit discovery uses `train` split or static connectome weights only; causal necessity/sufficiency is evaluated strictly on held-out `test` split across seeds `[11, 23, 44]`.

## Directory Structure
- `src/` — Model builders, checkpoint I/O, superposition/monosemanticity metrics, static connectome decoders, and causal intervention engines.
- `experiments/` — Reproducible multi-seed scaling experiments (`exp_i1_*`, `exp_i2_*`, ...).
- `checkpoints/` — Local trained PAULA and matched Backprop RSNN weights/states (gitignored).
- `results/` & `figures/` — Generated JSON experiment outputs and diagnostic plots (gitignored; reproduced by running `experiments/`).
