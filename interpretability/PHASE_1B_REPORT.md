# Phase 1B (`I1`) Statistical Synthesis & Audit: PAULA vs. Matched Backprop RSNNs

## 1. Experimental Integrity & Data Audit
- **Scope:** 36 trained models on held-out SHD unseen speakers (`n_bins=50`, `n_channels=140`, 20 spoken digit classes): 3 families (`PAULA`, `BP_Std`, rate-matched `BP_Sparse`) × 4 widths (`N ∈ {128, 256, 384, 512}`) × 3 seeds (`[11, 23, 44]`).
- **Integrity checks (`exp_i1_backprop_comparison.json`):**
  - `36/36` unique `(family, width, seed)` records present; `0` NaN or Inf values anywhere in the tree.
  - **Zero test leakage verified** in [`metrics.py`](file:///Users/arterialist/Projects/agi-research/neuron-model/interpretability/src/metrics.py) and [`interventions.py`](file:///Users/arterialist/Projects/agi-research/neuron-model/interpretability/src/interventions.py): all activity selectivity scores (`s_act`), preferred-class assignments, linear probes, and signed-vs-positive static readout selection (`use_signed`, consistently selecting `s_static_signed` across all 36 models) use strictly `train` data or static weights. All causal necessity, sufficiency, and steering metrics are evaluated strictly on held-out unseen test speakers.
  - **Rate matching verified:** `PAULA` (`4.79` spikes/neuron) and `BP_Sparse` (`4.82` spikes/neuron) are matched across all 12 `(width, seed)` pairs (paired `t = -0.46, p = 0.657`), whereas `BP_Std` fires `2.24×` more (`10.74` spikes/neuron, `p = 2.75e-8`). Crucially, `BP_Sparse` achieves sparsity by killing **`20.8%`** of its hidden units (`dead_neuron_frac`), whereas `PAULA` maintains **`2.4%`** dead neurons (`t = -18.38, p = 1.32e-9`) via homeostatic threshold regulation.
  - **Denominator floor audit:** `selectivity_ratio` floors collateral drop at `0.5 pp`; observed mean collateral drops at 10% ablation range from `8.72` to `19.10 pp`, so the floor is never triggered.

---

## 2. Per-Width Scaling Table (Mean ± Sample SD, `n=3` seeds)

| Metric | Family | `N=128` | `N=256` | `N=384` | `N=512` |
|---|---|---:|---:|---:|---:|
| **Test Acc (%)** | PAULA | `82.10 ± 1.79` | `84.78 ± 0.48` | `84.67 ± 1.88` | **`85.16 ± 1.13`** |
| | BP_Std | `83.11 ± 0.60` | `82.76 ± 0.47` | `83.11 ± 1.65` | `83.95 ± 0.55` |
| | BP_Sparse | `81.14 ± 0.46` | `81.33 ± 0.70` | `82.64 ± 0.74` | `83.58 ± 0.34` |
| **Spikes / Neuron** | PAULA | `5.24 ± 0.34` | `4.83 ± 0.09` | `4.58 ± 0.07` | `4.50 ± 0.07` |
| | BP_Std | `13.08 ± 0.56` | `11.35 ± 0.37` | `9.85 ± 0.26` | `8.68 ± 0.20` |
| | BP_Sparse | `5.32 ± 0.18` | `4.70 ± 0.01` | `4.64 ± 0.02` | `4.62 ± 0.03` |
| **Dead Neuron Frac** | PAULA | **`0.02 ± 0.02`** | **`0.03 ± 0.01`** | **`0.02 ± 0.01`** | **`0.03 ± 0.01`** |
| | BP_Std | `0.04 ± 0.01` | `0.05 ± 0.01` | `0.07 ± 0.01` | `0.09 ± 0.01` |
| | BP_Sparse | `0.21 ± 0.04` | `0.23 ± 0.04` | `0.20 ± 0.02` | `0.19 ± 0.02` |
| **Rate SI (test)** | PAULA | `0.17 ± 0.01` | `0.17 ± 0.01` | `0.19 ± 0.00` | `0.18 ± 0.00` |
| | BP_Std | `0.32 ± 0.01` | `0.36 ± 0.02` | `0.39 ± 0.01` | `0.40 ± 0.01` |
| | BP_Sparse | **`0.43 ± 0.01`** | **`0.46 ± 0.01`** | **`0.46 ± 0.01`** | **`0.46 ± 0.00`** |
| **Abl10 Static Tgt Drop (pp)** | PAULA | **`74.09 ± 1.29`** | **`79.14 ± 1.37`** | **`81.84 ± 1.67`** | **`81.64 ± 2.33`** |
| | BP_Std | `63.59 ± 3.36` | `65.70 ± 3.06` | `66.47 ± 1.72` | `66.84 ± 2.43` |
| | BP_Sparse | `55.60 ± 0.88` | `64.98 ± 1.29` | `66.26 ± 1.29` | `65.66 ± 0.95` |
| **Abl10 Static Col Drop (pp)** | PAULA | **`11.40 ± 1.55`** | **`11.94 ± 2.92`** | **`8.72 ± 1.08`** | **`9.04 ± 1.54`** |
| | BP_Std | `18.12 ± 3.78` | `19.10 ± 0.87` | `17.94 ± 1.12` | `17.03 ± 0.80` |
| | BP_Sparse | `13.74 ± 1.53` | `16.47 ± 0.31` | `16.55 ± 2.16` | `15.12 ± 0.81` |
| **SR10 Static (`Tgt/Col`)** | PAULA | **`6.59 ± 0.97`** | **`6.94 ± 1.95`** | **`9.49 ± 1.29`** | **`9.18 ± 1.38`** |
| | BP_Std | `3.59 ± 0.59` | `3.44 ± 0.21` | `3.72 ± 0.32` | `3.93 ± 0.23` |
| | BP_Sparse | `4.08 ± 0.44` | `3.95 ± 0.15` | `4.04 ± 0.44` | `4.35 ± 0.27` |
| **Crit Frac 40pp Static** | PAULA | **`0.04 ± 0.00`** | **`0.04 ± 0.00`** | **`0.03 ± 0.00`** | **`0.03 ± 0.00`** |
| (Col Drop at 40pp, pp) | | (`3.72 ± 1.31`) | (`3.78 ± 0.57`) | (`2.04 ± 0.47`) | (`1.70 ± 0.37`) |
| | BP_Std | `0.06 ± 0.00` (`9.09`) | `0.06 ± 0.00` (`8.77`) | `0.06 ± 0.01` (`8.13`) | `0.05 ± 0.00` (`6.82`) |
| | BP_Sparse | `0.07 ± 0.00` (`8.75`) | `0.06 ± 0.00` (`7.67`) | `0.05 ± 0.00` (`6.74`) | `0.05 ± 0.00` (`6.04`) |
| **Suf20 Static BalAcc (%)** | PAULA | `50.61 ± 0.58` | `50.08 ± 0.05` | `50.04 ± 0.04` | `50.01 ± 0.01` |
| | BP_Std | `59.94 ± 1.48` | `58.80 ± 1.55` | `58.06 ± 0.88` | `57.12 ± 0.26` |
| | BP_Sparse | **`62.66 ± 1.77`** | **`60.92 ± 0.91`** | **`59.51 ± 0.75`** | **`58.98 ± 0.41`** |
| **Steer 2σ Static Flip (%)** | PAULA | `51.63 ± 2.18` | `64.37 ± 1.47` | `66.98 ± 2.39` | `70.28 ± 1.80` |
| | BP_Std | `49.93 ± 1.36` | `63.98 ± 3.31` | `73.00 ± 1.18` | `77.85 ± 4.00` |
| | BP_Sparse | **`60.19 ± 3.27`** | **`74.78 ± 3.46`** | **`80.95 ± 3.36`** | **`83.42 ± 5.23`** |
| **Steer 2σ Static Prec (%)** | PAULA | **`76.18 ± 1.27`** | **`85.97 ± 1.19`** | **`89.20 ± 1.39`** | **`90.36 ± 2.21`** |
| | BP_Std | `59.75 ± 2.12` | `71.66 ± 2.85` | `78.79 ± 1.58` | `82.34 ± 3.69` |
| | BP_Sparse | `65.47 ± 3.98` | `77.35 ± 3.28` | `83.10 ± 3.30` | `85.53 ± 4.68` |
| **Steer 2σ Flip / Extra Spk** | PAULA | **`66.46 ± 2.92`** | **`79.91 ± 1.47`** | **`84.69 ± 3.15`** | **`88.61 ± 2.55`** |
| | BP_Std | `8.02 ± 0.40` | `10.38 ± 0.73` | `11.95 ± 0.65` | `12.98 ± 0.73` |
| | BP_Sparse | `10.02 ± 0.44` | `13.41 ± 1.04` | `15.24 ± 0.48` | `15.89 ± 1.27` |

*(Random-10% ablation drops only `2.17–7.06 pp` across all families; random-10% steering at `2σ` flips only `0.71–3.55%` to target.)*

---

## 3. Paired Statistical Tests Across All 12 `(width, seed)` Pairs

| Metric | PAULA Mean | vs. BP_Sparse (`Δ`, Cohen's `d_z`, `p`, wins) | vs. BP_Std (`Δ`, Cohen's `d_z`, `p`, wins) |
|---|---:|---|---|
| **Test Acc (%)** | `84.18` | `+2.00`, `d_z=+1.12`, `p=2.51e-3`, `10/12` | `+0.94`, `d_z=+0.56`, `p=0.080`, `10/12` |
| **Dead Neuron Frac** | `0.024` | `-0.183`, `d_z=-5.31`, `p=1.32e-9`, `0/12` (lower better) | `-0.038`, `d_z=-1.43`, `p=4.33e-4`, `1/12` |
| **Abl10 Static Tgt Drop (pp)** | `79.18` | **`+16.05`**, `d_z=+5.79`, `p=5.22e-10`, **`12/12`** | **`+13.52`**, `d_z=+3.84`, `p=4.01e-8`, **`12/12`** |
| **Abl10 Static Col Drop (pp)** | `10.28` | **`-5.20`**, `d_z=-1.70`, `p=1.03e-4`, `1/12` | **`-7.77`**, `d_z=-3.25`, `p=2.21e-7`, `0/12` |
| **SR10 Static (`Tgt/Col`)** | `8.05` | **`+3.95`**, `d_z=+2.12`, `p=1.46e-5`, **`12/12`** | **`+4.38`**, `d_z=+2.53`, `p=2.70e-6`, **`12/12`** |
| **SR10 Static (`Tgt/|Col|`)** | `5.36` | **`+2.11`**, `d_z=+2.55`, `p=2.50e-6`, **`12/12`** | **`+2.33`**, `d_z=+3.04`, `p=4.42e-7`, **`12/12`** |
| **Crit Col at 40pp Static (pp)** | `2.81` | **`-4.49`**, `d_z=-3.66`, `p=6.66e-8`, `0/12` | **`-5.39`**, `d_z=-5.59`, `p=7.61e-10`, `0/12` |
| **Steer 2σ Static Prec (%)** | `85.43` | **`+7.57`**, `d_z=+1.81`, `p=6.22e-5`, **`12/12`** | **`+12.29`**, `d_z=+3.09`, `p=3.70e-7`, **`12/12`** |
| **Steer 2σ Static Flip (%)** | `63.31` | `-11.52`, `d_z=-2.41`, `p=4.32e-6`, `0/12` | `-2.88`, `d_z=-0.59`, `p=0.064`, `4/12` |
| **Steer 2σ Flip / Extra Spike** | `79.92` | **`+66.28`**, `d_z=+9.71`, `p=1.91e-12`, **`12/12`** | **`+69.08`**, `d_z=+9.77`, `p=1.79e-12`, **`12/12`** |
| **Rate SI (test)** | `0.18` | `-0.27`, `d_z=-23.83`, `p=1.02e-16`, `0/12` | `-0.19`, `d_z=-6.76`, `p=9.81e-11`, `0/12` |
| **Static Rho± (weight vs act)** | `0.52` | `-0.16`, `d_z=-10.01`, `p=1.38e-12`, `0/12` | `-0.12`, `d_z=-11.18`, `p=4.13e-13`, `0/12` |
| **Suf20 Static BalAcc (%)** | `50.18` | `-10.33`, `d_z=-6.38`, `p=1.81e-10`, `0/12` | `-8.29`, `d_z=-6.80`, `p=9.11e-11`, `0/12` |

---

## 4. Mechanistic Double Dissociation & Skeptical Caveats

1. **Opposite Static-vs-Activity Causal Hierarchy (Sign Reversal):**
   - Within **PAULA**, ablating neurons ranked purely by **static readout weights** (`s_static`) causes **`+25.41 pp` larger target drop** than ranking by empirical train-set firing selectivity (`79.18` vs `53.77 pp`, `t = +23.90, p = 7.86e-11`; `SR10 = 8.05×` vs `4.74×`).
   - Within **both Backprop families**, the sign reverses: activity ranking outperforms static ranking (`BP_Std`: `70.81` vs `65.65 pp`, `p = 2.30e-5`; `BP_Sparse`: `65.93` vs `63.13 pp`, `p = 5.17e-3`).
   - **Mechanism:** PAULA's homeostatic firing regulation (`f_target=0.10`) + decorrelating local plasticity keeps almost every neuron (`97.6%`) broadly active (`k_eff = 18.4 / 20`, `SI = 0.18`), preventing single-neuron class specialization while concentrating class-causal credit tightly in static synaptic projections (`W_ro`). Backprop instead shapes individual hidden units into higher-SI rate detectors (`SI = 0.37–0.46`) coupled through recurrent dynamics, making single-neuron ablation messier (`15.5–18.1 pp` collateral) even when rate-matched.

2. **Brutal Caveat 1 — Static Engrams Are Necessary, NOT Sufficient in Isolation:**
   - When 80% of hidden units are silenced and only the top-20% static-engram neurons remain (`Suf20_st`), **PAULA collapses to chance balanced accuracy (`50.18%`, `FPR = 99.6%`)**, worse than keeping 20% random neurons (`65.7%`). Even in Backprop, `Suf20_st` (`58.5–60.5%`) underperforms `Suf20_rnd` (`62.5–64.3%`).
   - **Why:** Keeping only pro-`c` readout neurons strips away all competing-class evidence and E/I balance; because PAULA hidden neurons are polysemantic (`SI = 0.18`), they still fire on non-`c` inputs and saturate logit `c` (`FPR → 99.9%`). Thus static readout handles are **surgical ablation and steering levers**, not standalone class recognizers.

3. **Brutal Caveat 2 — Raw Steering Flip Rate & Current-Scale Normalization:**
   - `BP_Sparse` attains higher raw target-flip rates at `2σ` (`74.8%` vs `63.3%`, `p = 4.3e-6`), while PAULA attains higher precision (`85.4%` vs `77.9%`, `12/12` wins) and `~6×` higher flips per extra spike (`79.9` vs `13.6 %/spike`).
   - Part of PAULA's `0.79` extra-spike budget (vs `5.54–6.13` in BP) reflects its intrinsic biophysical rate clamps (refractory period `c=4`, SFA, and E/I shunting) rather than purely synaptic efficiency—meaning `gain * I_std` drives less total spike surge in PAULA. Phase 2 steering tests must therefore report **minimal-current / minimal-spike dose-response thresholds** directly alongside precision.

4. **Brutal Caveat 3 — Sensory Connectome Decodability:**
   - Pure sensory-weight Mantel `r` is low in PAULA (`0.03`) and `BP_Sparse` (`0.03`), vs `0.29` in `BP_Std`. In PAULA, dendritic 2-branch bipolar NMDA nonlinearity + plastic conduction delays mean input-weight cosine similarity does not linearly predict rate tuning—motivating Phase 2 (`I2A`) to inspect **consolidated STC tags, `W_exc`/`W_inh`/`W_ro`, and multi-task engram separation** directly.
