# Phase 3 (`I3A` & `I3B`) Mechanistic Interpretability Report: Engram Crystallization, Causal STC Pinning, Top-K SAE Superposition Bridge & Biophysical Hijack Firewall

## Executive Summary
Phase 3 tests three falsifiable mechanistic hypotheses across **114 evaluated models** (`0` NaNs/Infs across all 5 result JSONs; zero test leakage; all causal evaluators verified exact):
1. **Experiment `I3A` (54 trajectories: 27 cross-domain `SHD → N-MNIST` + 27 same-channel `SHD` 5-task peak-to-final pinning across `N ∈ {128, 256, 384}` × 3 seeds):**
   - **Causal STC Pinning Proven (`p = 1.91e-13`):** On shared-channel sequential `SHD`, intact `PAULA_Unified_CL` (LC-NE + Frey-Morris STC + HLOP, 0% replay) pins every task's peak-to-final top-10% static readout engram at **`Jaccard = 0.998 ± 0.004`** (`W_ro` column cosine **`1.000 ± 0.000`**, hidden representation cosine **`0.997 ± 0.001`**), holding forgetting to **`15.7 ± 2.2 pp`** (`60.6%` final acc).
   - **Ablating STC (`Lesion_No_STC_PAULA`) unpins static engrams `14.7×` (`Jaccard: 0.998 → 0.068`, `t = +93.49, p = 1.91e-13`; `W_ro` cosine: `1.000 → 0.136`, `p = 1.30e-8`)**, driving catastrophic forgetting to **`78.9 ± 3.5 pp`** (`t = -34.26, p = 5.76e-10`) *even though hidden spike representations remain largely intact (`RepCos = 0.894`)*.
   - **Two-Mode Forgetting Double Dissociation:** Sequential Backprop (`BP_Sequential_Sparse`, `92.1 ± 1.6 pp` forgetting) suffers **full hidden representational collapse (`RepCos = 0.341`)** alongside readout drift (`Jaccard = 0.380`), whereas `Lesion_No_STC_PAULA` fails via **pure readout-engram overwrite** (`Jaccard = 0.068`, `RepCos = 0.894`). Across all 27 models, the combined pinning index `Jaccard × RepCos` explains **`R² = 0.944`** (`r = -0.972, p = 3.58e-17`) of catastrophic forgetting (`Static Jaccard` alone: `R² = 0.767, p = 2.2e-9`; skeptical caveat: because models cluster into three discrete regimes, rank correlation is more modest, `Spearman ρ = -0.479`).
2. **Experiment `I3B` Part 1 (72 Top-K SAEs across ALL 36 saved Phase 1B SHD checkpoints: `PAULA`, `BP_Std`, `BP_Sparse` × `N ∈ {128, 256, 384, 512}` × 3 seeds):**
   - **Falsifiable Surprise — PAULA Operates in True Linear Superposition, So SAEs Unlock `5×–6×` Sharper Causal Features in PAULA While Splitting Already Axis-Aligned Backprop Units!**
   - Using exact residual-preserving ablation (`F_int = F - Z_abl @ W_dec`, zero reconstruction-error confound) at equal feature count (`m = 0.10 · 4N`), an unsupervised Top-K SAE (`4×` expansion) jumps PAULA's causal selectivity `SR_abs` from **`3.73×` (raw static) → `18.83×` (SAE 4× Activity) → `21.00×` (SAE 4× Static `W_dec @ W_ro`, zero labels!)** — beating BOTH `BP_Std SAE 4×` (**`7.93×` act / `9.45×` static**, `12/12` wins, `p <= 4.9e-7`) AND `BP_Sparse SAE 4×` (**`10.70×` act / `11.83×` static**, `12/12` wins, `p <= 1.0e-6`) by **`~2×` at every width!**
   - Simultaneously, out-of-sample monosemanticity (`SI`) shows an **opposite sign across architectures**: Top-K SAE (`2×`) **increases** PAULA `SI` (`0.333 → 0.520`, `+0.187`), whereas it **decreases** `BP_Std` (`0.481 → 0.405`, `-0.076`) and `BP_Sparse` (`0.561 → 0.525`, `-0.036`) via feature splitting at wide `N = 256..512` (where Backprop already sits on a low-dimensional axis-aligned manifold, `FVE = 0.93–0.94` vs. PAULA's higher-dimensional superposed manifold `FVE = 0.79`).
3. **Experiment `I3B` Part 2 (18 `k-WTA` Pareto sweeps + 6 biophysical necessity/sufficiency dissections):**
   - **Hypothesis Falsified:** Our Phase 2A hypothesis that somatic `k-WTA` (`20%` cap) caused PAULA's hijack firewall is **causally falsified on both sides**: removing `k-WTA` in `PAULA_Unified_CL` (`k = 20% → 100%`) changes cross-domain hijacking by **`0.00 pp`** (`3.23% → 3.23%, p = 1.00`), while adding post-hoc `20%` `k-WTA` to `BP_Joint_Sparse` **amplifies cross-domain hijacking by `+21.25 pp`** (`64.32% → 85.57%`, `9/9` models, `t = +10.92, p = 4.39e-6`) because winner-take-all competition lets strongly depolarized injected neurons crowd out genuine sensory spikes!
   - **True Firewall Isolated (Symmetric Necessity + Sufficiency Proof):** Dissecting PAULA's remaining inference biophysics proves the **cell-intrinsic absolute refractory period (`c = 4`)** is the exact hijack firewall:
     - *Necessity in PAULA (`N=128`, 3 seeds):* Ablating `c = 4 → c = 0` alone explodes cross-domain hijacking **`6.4×` (`6.2% → 39.8%`)** and spike surge `3.5×` (`0.50 → 1.76`) with only `0.7 pp` accuracy shift (`63.8% → 63.1%`).
     - *Sufficiency in Backprop (`N=128`, 3 seeds):* Injecting post-hoc `c = 4` into `BP_Joint_Sparse` slashes cross-domain hijacking **`3.7×` (`44.9% → 12.3%`)** and spike surge `4.4×` (`2.41 → 0.55`), whereas adding global E/I shunting *amplifies* hijacking (`44.9% → 65.6%`) for the exact same winner-take-all suppression reason as `k-WTA`!

---

## 1. Experiment `I3A`: Engram Crystallization & Causal STC Pinning

### 1.1 Forensic Audit of Cross-Domain (`t = 0..10`) vs. Same-Channel Peak-to-Final Pinning
On the 10-task cross-domain `SHD → N-MNIST` stream (`exp_i3a_crystallization.json`, 27 models):
- `PAULA_Unified_CL` climbs steadily across Domain 1 (`SHD` `t=1..5`: `19.6% → 58.3%` at `N=384`, retaining all 5 tasks) and Domain 2 (`N-MNIST` `t=6..10`: `80.1%`, overall `67.0%`), with zero-data `static_ro_dom_auroc` crystallizing smoothly from `0.48` (`t=0`) → `0.78` (`t=5`) → `0.95` (`t=10`) and STC tag `domAUC` reaching `0.95–0.98`.
- **Critical forensic finding:** Measuring forgetting only across the cross-domain boundary (`t=5 → t=10`) gave a deceptively weak `R² = 0.18` because BOTH `Lesion_No_STC_PAULA` (`19.4%` at `t=5`) and `BP_Sequential_Sparse` (`19.8%` at `t=5`) had **already forgotten Tasks 0..3 before `t=5`**, leaving only Task 4 (which was passively spared across `t=5 → 10` because visual inputs use disjoint channels `[140:268]`), AND because subtracting `mean(W_ro[:, 10:20])` shifted relative cross-domain margins even while PAULA's actual `W_ro[:, 0:10]` columns stayed pinned at `cosine = 1.000`.
- **Clean Same-Channel Peak-to-Final Proof (`exp_i3a_within_domain_pinning.json`, 27 models on shared 140-ch SHD 5-task):** Tracking each task's own readout columns `W_ro[:, 2k:2k+2]`, pure column-own top-10% engram Jaccard, and hidden spike representations from exact peak (`t = k+1`) to final (`t = 5`) cleanly separates all three mechanisms:

| Family (`n=9` models across `N ∈ {128, 256, 384}`) | Final 5-Task Acc (%) | Peak→Final Forgetting (pp) | Static Engram Jaccard | `W_ro` Column Cosine | Hidden Rep Cosine |
|---|---:|---:|---:|---:|---:|
| **`PAULA_Unified_CL` (STC + HLOP)** | **`60.6 ± 3.3`** | **`15.7 ± 2.2`** | **`0.998 ± 0.004`** | **`1.000 ± 0.000`** | **`0.997 ± 0.001`** |
| **`Lesion_No_STC_PAULA` (STC/HLOP Ablated)** | `19.4 ± 0.2` | `78.9 ± 3.5` | **`0.068 ± 0.031`** | **`0.136 ± 0.112`** | `0.894 ± 0.016` |
| **`BP_Sequential_Sparse` (Seq Backprop)** | `19.9 ± 0.1` | `92.1 ± 1.6` | `0.380 ± 0.023` | `0.664 ± 0.019` | **`0.341 ± 0.044`** |
| *Paired `PAULA` vs. `No_STC` (`n=9`)* | `p < 1e-9` | `d_z=-11.4, p=5.8e-10` | **`d_z=+31.2, p=1.9e-13`** | **`d_z=+7.7, p=1.3e-8`** | `d_z=+6.4, p=5.8e-8` |

*Figure (visually verified):* [`fig_i3a_crystallization_and_stc_pinning.png`](file:///Users/arterialist/Projects/agi-research/neuron-model/interpretability/figures/fig_i3a_crystallization_and_stc_pinning.png)

---

## 2. Experiment `I3B` Part 1: Top-K SAE Superposition Bridge vs. Native Static Weights

### 2.1 Aggregate Comparison Across All 36 Saved SHD Models (`N ∈ {128, 256, 384, 512}` × 3 Seeds)

| Family (`n=12`) | Raw 4-Win `SI` | SAE `2×` `SI` | SAE `4×` `SI` | Raw Static `SR_abs` | Raw Act `SR_abs` | SAE `2×` Act `SR_abs` | SAE `4×` Act `SR_abs` | SAE `4×` Static (`W_dec·W_ro`) `SR_abs` | SAE `4×` FVE / Rec Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PAULA** | `0.333` | **`0.520`** (`+0.187`) | `0.448` (`+0.115`) | `3.73` | `3.12` | **`18.74`** | **`18.83`** | **`21.00`** | `0.788` / `81.9%` |
| **BP_Std** | `0.481` | `0.405` (`-0.076`) | `0.302` (`-0.179`) | `7.54` | `4.65` | `7.59` | `7.93` | `9.45` | `0.937` / `82.3%` |
| **BP_Sparse** | **`0.561`** | `0.525` (`-0.036`) | `0.466` (`-0.095`) | `7.01` | `4.79` | `9.88` | `10.70` | `11.83` | `0.928` / `81.6%` |

- **Paired `PAULA` vs. `BP_Sparse` (`n=12`):** `SAE 4× Act SR_abs` **`18.83` vs. `10.70`** (`t = +13.70, p = 2.94e-8, 12/12` wins); `SAE 4× Static SR_abs` **`21.00` vs. `11.83`** (`t = +9.67, p = 1.03e-6, 12/12` wins).
- **Paired `PAULA` vs. `BP_Std` (`n=12`):** `SAE 4× Act SR_abs` **`18.83` vs. `7.93`** (`t = +13.81, p = 2.71e-8, 12/12` wins); `SAE 4× Static SR_abs` **`21.00` vs. `9.45`** (`t = +10.42, p = 4.88e-7, 12/12` wins).
- **Brutally Honest Interpretation:**
  1. Notice an important nuance comparing **readout-space linear feature zeroing** (`I3B` `rawSt`) vs. **full somatic recurrent silencing** (`Phase 1B` `SR10_st`): in pure readout-space linear zeroing without recurrent dynamics, `BP_Std`/`BP_Sparse` have higher `rawSt` (`7.0–7.5×`) than PAULA (`3.7×`) because Backprop's raw neurons are already monosemantic (`SI = 0.48–0.56`), whereas PAULA's homeostatic regulation keeps individual neurons polysemantic (`SI = 0.33`, `dead = 2%`) and spreads class signals across superposed assemblies (and in Phase 1B somatic silencing, Backprop's recurrent `W_rec` spreads collateral damage across classes, cutting BP's true somatic `SR10_st` down to `3.7–4.1×` while PAULA's somatic `SR10_st` climbs to `8.1–9.5×`!).
  2. When a **Top-K SAE** is applied, the data falsifies the naive claim that "only Backprop benefits from SAEs": **PAULA benefits dramatically MORE from a Top-K SAE (`5.0×–5.6×` selectivity jump, reaching `21.0×` via zero-label `W_dec @ W_ro`!)** precisely because PAULA genuinely packs higher-dimensional representations (`FVE = 0.79`) in **linear superposition**, whereas wide Backprop SNNs (`FVE = 0.94`, `SI = 0.51–0.57`) suffer classic SAE feature splitting (`SI` drops `-0.10` to `-0.27` at `N=512`)!

*Figure (visually verified):* [`fig_i3b_sae_vs_static_engrams.png`](file:///Users/arterialist/Projects/agi-research/neuron-model/interpretability/figures/fig_i3b_sae_vs_static_engrams.png)

---

## 3. Experiment `I3B` Part 2: Falsifying `k-WTA` & Isolating the True Biophysical Hijack Firewall (`c = 4`)

### 3.1 Falsification of the `k-WTA` Firewall Hypothesis (`n=9` Models/Family, `N ∈ {128, 256, 384}`)
- **`PAULA_Unified_CL` (`k=100%` off → `k=20%` default):** Cross-domain hijack at `6σ` is **`3.23% → 3.23%`** (`Δ = 0.00 pp, p = 1.00`). Even tightening to `k=10%` slightly *increases* within-domain steering (`19.0% → 24.4%` at `N=384`) while costing `8.8 pp` clean accuracy (`67.0% → 58.2%`).
- **`BP_Joint_Sparse` (`k=100%` native → `k=20%` post-hoc):** Cross-domain hijack **surges `+21.25 pp`** (`64.32% → 85.57%`, reaching **`96.1%`** at `N=384`; `9/9` models, `t = +10.92, p = 4.39e-6`) with `0.0 pp` clean accuracy loss (`89.3% → 89.4%`).

### 3.2 Symmetric Causal Necessity & Sufficiency of Refractory Clamping (`c = 4`, `N=128`, 3 Seeds)

| Family | Causal Variant | Multi-Dom Acc (%) | Base Spikes/N | `6σ` Within Flip (%) | **`6σ` Cross Hijack (%)** | `6σ` Extra Spikes |
|---|---|---:|---:|---:|---:|---:|
| **PAULA_Unified_CL** | **Intact (`c=4`, Shunt, Cos)** | `63.8` | `2.83` | `20.0` | **`6.2`** | `0.50` |
| | **`No_Refractory (c=0)`** | `63.1` | `7.39` | **`47.1`** | **`39.8` (`6.4×`)** | **`1.76`** |
| | `No_Shunting` | `62.9` | `2.96` | `15.7` | `2.4` | `0.52` |
| | `No_Cosine_RO (Linear)` | `43.3` | `2.83` | `17.2` | `7.2` | `0.50` |
| **BP_Joint_Sparse** | **Native BP (`c=0`, NoShunt, Lin)** | `87.9` | `4.06` | `57.7` | **`44.9`** | `2.41` |
| | **`Add_Refractory (c=4)`** | `82.3` | `1.93` | `28.9` | **`12.3` (`÷3.7`)** | **`0.55`** |
| | `Add_Shunting` | `84.3` | `3.45` | `71.3` | **`65.6` (`+20.7 pp`)** | `2.30` |
| | `Add_Cosine_RO` | `88.5` | `4.06` | `60.9` | `41.7` | `2.41` |

- **Direct Implication for LLM Activation Steering & Safety:** Global competitive mechanisms (`k-WTA`, lateral shunting inhibition, or Softmax/LayerNorm competition) **amplify** strong activation-steering / prompt-hijacking vectors by letting boosted units suppress authentic sensory features. True hijack resistance comes from **cell-intrinsic per-unit rate/amplitude clamping** (the absolute refractory period `c = 4` in PAULA, analogous to hard per-neuron activation clipping / bounded nonlinearities in neural networks), which caps every steered unit's maximum output bandwidth regardless of perturbation amplitude.

*Figure (visually verified):* [`fig_i3b_kwta_hijack_firewall_pareto.png`](file:///Users/arterialist/Projects/agi-research/neuron-model/interpretability/figures/fig_i3b_kwta_hijack_firewall_pareto.png)

---

## 4. Verification & Reproducibility
- **Automated `pytest` suite:**
  - `interpretability/tests/test_causal_controls.py` (`6 passed`)
  - `interpretability/tests/test_phase3_controls.py` (`4 passed`: verifies zero-error residual-preserving SAE ablation, unit-norm decoder atoms, exact OOS monosemanticity bounds, Jaccard/cosine pinning invariants, and exact `k=100%` native Backprop equivalence)
  - `interpretability/tests/test_i2b_neurophys.py` (`3 passed` in `paula-arc3/.venv`, cleanly skipped via `importorskip` in `neuron-model/.venv`)
- **Integrity:** All 5 Phase 3 JSON outputs have `0` NaNs/Infs and remain gitignored under `interpretability/results/` and `interpretability/figures/`.
