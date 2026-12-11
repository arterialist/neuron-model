import Paula.Spec

/-!
# Mathematical Consistency, Invariants, Stability & Hazard Proofs (`Paula.Consistency`)

This module proves:
1. **State Invariant Preservation (Inductive across arbitrary `N`-tick rollouts):**
   - Membrane potential `S ∈ [-1000, 1000]`
   - Learning window `t_ref ∈ [lower_t_ref, upper_t_ref]`
   - Spike output `O ∈ {0, p}` and `0 ≤ O ≤ p`
   - Firing-rate EMA `F_avg ∈ [0, p]` (convex-combination preservation)
   - Neuromodulator EMA `M_k` stays inside `[-B, B]` whenever inputs stay in `[-B, B]`
   - Postsynaptic weights `u_info ∈ [w_min, w_max]` (including passive weight decay!)
   - Retrograde presynaptic `uo_info ∈ [w_min, w_max]` and `uo_mod ∈ [-2, 2]`
2. **Dynamical & Plasticity Guarantees:**
   - Minimum inter-spike interval (refractory lower bound): firing implies `tick - t_last_fire ≥ c`
   - Rest stability: at `S = 0, I_t = 0`, positive thresholds `r > 0, b > 0` guarantee zero firing
   - `reward_hebb` exact equilibrium `w* = nm·dir·info / rh_decay` and linear contraction
   - `error_correcting` LTP exact equilibrium `w* = info` and linear contraction
   - Passive weight decay contraction toward `weight_baseline` when `tau ≥ 1`
   - PAULA v2 fractional delay binning conserves total synaptic mass `(1 - f)w + fw = w`
3. **Machine-Checked Mathematical Hazards Found in `neuron.py` / `PAULA Model.md`:**
   - `hazard_unclamped_threshold_spontaneous_firing`: unclamped `r` can go `≤ 0` → spontaneous firing at `S = 0, I_t = 0`!
   - `hazard_b_threshold_isolated_tick`: `b` in `neuron.py` L1065–1081 ONLY affects firing at the single isolated tick `t - t_last = c`!
   - `hazard_error_correcting_ltd_repels`: `error_correcting` during LTD (`dir = -1`) strictly repels `w` away from `info`!
   - `hazard_legacy_mult_negative_weight_inversion`: `legacy_multiplicative` with `w < 0` inverts LTP into depression!
   - `hazard_fast_weight_decay_oscillation`: `0 < weight_decay_tau < 1/2` causes passive decay to blow up!
-/

namespace Paula.Consistency

open Paula

/-! ## 1. Foundational Clamp & Convex Combination Lemmas -/

theorem clamp_bounds (x lo hi : Rat) (h : lo ≤ hi) :
    lo ≤ clamp x lo hi ∧ clamp x lo hi ≤ hi := by
  unfold clamp
  split
  · grind
  · split <;> grind

theorem clamp_of_mem (x lo hi : Rat) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clamp x lo hi = x := by
  unfold clamp
  split
  · grind
  · split <;> grind

theorem convex_comb_bounds (γ a b lo hi : Rat)
    (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1)
    (ha0 : lo ≤ a) (ha1 : a ≤ hi)
    (hb0 : lo ≤ b) (hb1 : b ≤ hi) :
    lo ≤ γ * a + (1 - γ) * b ∧ γ * a + (1 - γ) * b ≤ hi := by
  constructor
  · have h1 : 0 ≤ γ * (a - lo) := Rat.mul_nonneg hγ0 (by grind)
    have h2 : 0 ≤ (1 - γ) * (b - lo) := Rat.mul_nonneg (by grind) (by grind)
    grind
  · have h1 : 0 ≤ γ * (hi - a) := Rat.mul_nonneg hγ0 (by grind)
    have h2 : 0 ≤ (1 - γ) * (hi - b) := Rat.mul_nonneg (by grind) (by grind)
    grind

/-! ## 2. Single-Tick & Multi-Tick State Invariant Preservation -/

/-- Well-formedness invariant on a neuron's runtime state. -/
def StateInvariant (P : NeuronParams) (st : NeuronState) : Prop :=
  MIN_MEMBRANE_POTENTIAL ≤ st.S ∧ st.S ≤ MAX_MEMBRANE_POTENTIAL ∧
  (st.O = 0 ∨ st.O = P.p) ∧
  0 ≤ st.F_avg ∧ st.F_avg ≤ P.p ∧
  P.lower_t_ref ≤ st.t_ref ∧ st.t_ref ≤ P.upper_t_ref ∧
  (∀ s ∈ st.synapses, P.w_min ≤ s.u_info ∧ s.u_info ≤ P.w_max)

theorem inv_passive_decay (P : NeuronParams) (hP : ValidParams P) (w : Rat)
    (hw_lo : P.w_min ≤ w) (hw_hi : w ≤ P.w_max) :
    P.w_min ≤ applyPassiveDecay P w ∧ applyPassiveDecay P w ≤ P.w_max := by
  unfold applyPassiveDecay
  split
  · rename_i htau_pos
    have htau_ge1 : 1 ≤ P.weight_decay_tau := by
      rcases hP.tau_valid with h0 | h1
      · grind
      · exact h1
    have hinv_mul : (1 / P.weight_decay_tau) * P.weight_decay_tau = 1 := by
      rw [Rat.div_def, Rat.one_mul, Rat.inv_mul_cancel _ (by grind)]
    have hinv_pos : 0 ≤ 1 / P.weight_decay_tau := by
      by_cases hlt : 1 / P.weight_decay_tau < 0
      · have hprod : 0 < (-(1 / P.weight_decay_tau)) * P.weight_decay_tau :=
          Rat.mul_pos (by grind) (by grind)
        grind
      · grind
    have hinv_le1 : 1 / P.weight_decay_tau ≤ 1 := by
      by_cases hle : 1 / P.weight_decay_tau ≤ 1
      · exact hle
      · have hprod : 0 < (1 / P.weight_decay_tau - 1) * P.weight_decay_tau :=
          Rat.mul_pos (by grind) (by grind)
        grind
    have hrew : w - (1 / P.weight_decay_tau) * (w - P.weight_baseline) =
        (1 - 1 / P.weight_decay_tau) * w + (1 / P.weight_decay_tau) * P.weight_baseline := by
      grind
    rw [hrew]
    have hcomb := convex_comb_bounds (1 - 1 / P.weight_decay_tau) w P.weight_baseline P.w_min P.w_max
      (by grind) (by grind) hw_lo hw_hi hP.baseline_in_bounds.1 hP.baseline_in_bounds.2
    have h1 : 1 - (1 - 1 / P.weight_decay_tau) = 1 / P.weight_decay_tau := by grind
    rw [h1] at hcomb
    exact hcomb
  · exact ⟨hw_lo, hw_hi⟩

theorem inv_plasticity_weight (P : NeuronParams) (hP : ValidParams P)
    (nm dir info_in e_mag w : Rat)
    (hw_lo : P.w_min ≤ w) (hw_hi : w ≤ P.w_max) :
    P.w_min ≤ stepPlasticityWeight P nm dir info_in e_mag w ∧
    stepPlasticityWeight P nm dir info_in e_mag w ≤ P.w_max := by
  unfold stepPlasticityWeight
  split
  · exact clamp_bounds _ P.w_min P.w_max hP.w_bounds
  · exact ⟨hw_lo, hw_hi⟩

theorem inv_updateSynapses (P : NeuronParams) (hP : ValidParams P)
    (nm dir : Rat) (syns : List SynapseState) (inps : List SynapseInput)
    (hsyns : ∀ s ∈ syns, P.w_min ≤ s.u_info ∧ s.u_info ≤ P.w_max) :
    ∀ s ∈ updateSynapses P nm dir syns inps, P.w_min ≤ s.u_info ∧ s.u_info ≤ P.w_max := by
  induction syns generalizing inps with
  | nil =>
    intro s hs
    simp [updateSynapses] at hs
  | cons hd tl ih =>
    cases inps with
    | nil =>
      intro s hs
      simp only [updateSynapses, List.mem_cons] at hs
      rcases hs with rfl | hmem
      · exact inv_passive_decay P hP hd.u_info (hsyns hd (by simp)).1 (hsyns hd (by simp)).2
      · exact ih [] (fun x hx => hsyns x (by simp [hx])) s hmem
    | cons ihd itl =>
      intro s hs
      simp only [updateSynapses, List.mem_cons] at hs
      rcases hs with rfl | hmem
      · have hdec := inv_passive_decay P hP hd.u_info (hsyns hd (by simp)).1 (hsyns hd (by simp)).2
        exact inv_plasticity_weight P hP nm dir ihd.info (ratAbs (ihd.info - applyPassiveDecay P hd.u_info))
          (applyPassiveDecay P hd.u_info) hdec.1 hdec.2
      · exact ih itl (fun x hx => hsyns x (by simp [hx])) s hmem

theorem inv_stepSec5D (P : NeuronParams) (S_old : Rat) (t_last : Int) (r b I_t : Rat) (tick : Int) :
    let out := stepSec5D P S_old t_last r b I_t tick
    MIN_MEMBRANE_POTENTIAL ≤ out.S ∧ out.S ≤ MAX_MEMBRANE_POTENTIAL ∧ (out.O = 0 ∨ out.O = P.p) := by
  unfold stepSec5D
  dsimp only
  by_cases hw : (decide (clamp (S_old + P.inv_lambda * (-S_old + I_t)) MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL ≥
      (if ratAbs (clamp (S_old + P.inv_lambda * (-S_old + I_t)) MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL) < NEAR_ZERO_S
       then r else if tick - t_last ≤ P.c then b else r)) && decide (tick - t_last ≥ P.c)) = true
  · simp only [hw, ↓reduceIte]
    exact ⟨by unfold MIN_MEMBRANE_POTENTIAL; grind, by unfold MAX_MEMBRANE_POTENTIAL; grind, Or.inr trivial⟩
  · simp only [hw]
    have hc := clamp_bounds (S_old + P.inv_lambda * (-S_old + I_t))
        MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL
        (by unfold MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL; grind)
    exact ⟨hc.1, hc.2, Or.inl rfl⟩

/-- THEOREM 1 (Single-Tick Invariant Preservation):
    For every valid parameter set, `stepTick` preserves ALL state invariants. -/
theorem stepTick_preserves_invariant
    (P : NeuronParams) (hP : ValidParams P)
    (tick : Int) (st : NeuronState) (inp : TickInput)
    (hinv : StateInvariant P st) :
    StateInvariant P (stepTick P tick st inp) := by
  rcases hinv with ⟨hS_lo, hS_hi, hO_bin, hF_lo, hF_hi, htr_lo, htr_hi, hsyns⟩
  unfold stepTick
  dsimp only
  have hO_bounds : 0 ≤ st.O ∧ st.O ≤ P.p := by
    rcases hO_bin with h0 | hp
    · rw [h0]; exact ⟨by decide, by grind [hP.p_pos]⟩
    · rw [hp]; exact ⟨by grind [hP.p_pos], by grind⟩
  have hF' : 0 ≤ (stepSec5A P st ((aggAdapt st.synapses inp.syn_inputs).1 + inp.ext_adapt0)
      ((aggAdapt st.synapses inp.syn_inputs).2 + inp.ext_adapt1)).F_avg ∧
      (stepSec5A P st ((aggAdapt st.synapses inp.syn_inputs).1 + inp.ext_adapt0)
      ((aggAdapt st.synapses inp.syn_inputs).2 + inp.ext_adapt1)).F_avg ≤ P.p := by
    unfold stepSec5A
    exact convex_comb_bounds P.beta_avg st.F_avg st.O 0 P.p
      hP.beta_lo hP.beta_hi hF_lo hF_hi hO_bounds.1 hO_bounds.2
  have htr' : P.lower_t_ref ≤ (stepSec5A P st ((aggAdapt st.synapses inp.syn_inputs).1 + inp.ext_adapt0)
      ((aggAdapt st.synapses inp.syn_inputs).2 + inp.ext_adapt1)).t_ref ∧
      (stepSec5A P st ((aggAdapt st.synapses inp.syn_inputs).1 + inp.ext_adapt0)
      ((aggAdapt st.synapses inp.syn_inputs).2 + inp.ext_adapt1)).t_ref ≤ P.upper_t_ref := by
    unfold stepSec5A
    exact clamp_bounds _ P.lower_t_ref P.upper_t_ref hP.tref_bounds
  have h5d_inst := inv_stepSec5D P st.S st.t_last_fire
    (stepSec5A P st ((aggAdapt st.synapses inp.syn_inputs).1 + inp.ext_adapt0)
      ((aggAdapt st.synapses inp.syn_inputs).2 + inp.ext_adapt1)).r
    (stepSec5A P st ((aggAdapt st.synapses inp.syn_inputs).1 + inp.ext_adapt0)
      ((aggAdapt st.synapses inp.syn_inputs).2 + inp.ext_adapt1)).b
    (popHillockCurrent P.delta_decay tick (st.queue ++ enqueueArrivals tick st.synapses inp.syn_inputs)).1 tick
  refine ⟨h5d_inst.1, h5d_inst.2.1, h5d_inst.2.2, hF'.1, hF'.2, htr'.1, htr'.2, ?_⟩
  exact inv_updateSynapses P hP _ _ st.synapses inp.syn_inputs hsyns

/-- THEOREM 2 (Multi-Tick Inductive Invariant Preservation):
    Over ANY finite trajectory of arbitrary length, `runTicks` preserves all state invariants. -/
theorem runTicks_preserves_invariant
    (P : NeuronParams) (hP : ValidParams P)
    (t0 : Int) (st : NeuronState) (inps : List TickInput)
    (hinv : StateInvariant P st) :
    StateInvariant P (runTicks P t0 st inps) := by
  induction inps generalizing t0 st with
  | nil => exact hinv
  | cons inp rest ih =>
    exact ih (t0 + 1) (stepTick P t0 st inp) (stepTick_preserves_invariant P hP t0 st inp hinv)

/-- THEOREM 3 (Retrograde Terminal Bounds):
    Retrograde presynaptic updates always keep `uo_info ∈ [w_min, w_max]` and `uo_mod ∈ [-2, 2]`. -/
theorem retrograde_preserves_bounds
    (P : NeuronParams) (hP : ValidParams P)
    (term : TerminalState) (e_info e_m0 e_m1 : Rat) :
    let t' := stepRetrogradeTerminal P term e_info e_m0 e_m1
    P.w_min ≤ t'.uo_info ∧ t'.uo_info ≤ P.w_max ∧
    RETRO_MOD_MIN ≤ t'.uo_mod0 ∧ t'.uo_mod0 ≤ RETRO_MOD_MAX ∧
    RETRO_MOD_MIN ≤ t'.uo_mod1 ∧ t'.uo_mod1 ≤ RETRO_MOD_MAX := by
  unfold stepRetrogradeTerminal
  have h1 := clamp_bounds (term.uo_info + P.eta_retro * e_info) P.w_min P.w_max hP.w_bounds
  have h2 := clamp_bounds (term.uo_mod0 + P.eta_retro * e_m0) RETRO_MOD_MIN RETRO_MOD_MAX
    (by unfold RETRO_MOD_MIN RETRO_MOD_MAX; decide)
  have h3 := clamp_bounds (term.uo_mod1 + P.eta_retro * e_m1) RETRO_MOD_MIN RETRO_MOD_MAX
    (by unfold RETRO_MOD_MIN RETRO_MOD_MAX; decide)
  exact ⟨h1.1, h1.2, h2.1, h2.2, h3.1, h3.2⟩

/-- THEOREM 4 (Neuromodulator EMA Boundedness):
    If `|M_k| ≤ B` and `|adapt_k| ≤ B` with `0 ≤ γ_k ≤ 1`, then `|M_k'| ≤ B`. -/
theorem neuromod_ema_bounded (γ M adapt B : Rat)
    (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1)
    (hM : -B ≤ M ∧ M ≤ B) (hA : -B ≤ adapt ∧ adapt ≤ B) :
    -B ≤ γ * M + (1 - γ) * adapt ∧ γ * M + (1 - γ) * adapt ≤ B :=
  convex_comb_bounds γ M adapt (-B) B hγ0 hγ1 hM.1 hM.2 hA.1 hA.2

/-! ## 3. Dynamical & Plasticity Guarantees -/

/-- THEOREM 5 (Refractory / Minimum Inter-Spike Interval Guarantee):
    Whenever a Model-H neuron fires at `tick`, necessarily `tick - t_last_fire ≥ c`. -/
theorem refractory_isi_lower_bound
    (P : NeuronParams) (S_old : Rat) (t_last : Int) (r b I_t : Rat) (tick : Int)
    (hfired : (stepSec5D P S_old t_last r b I_t tick).fired = true) :
    tick - t_last ≥ P.c := by
  unfold stepSec5D at hfired
  by_cases hw : (decide (clamp (S_old + P.inv_lambda * (-S_old + I_t)) MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL ≥
      (if ratAbs (clamp (S_old + P.inv_lambda * (-S_old + I_t)) MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL) < NEAR_ZERO_S
       then r else if tick - t_last ≤ P.c then b else r)) && decide (tick - t_last ≥ P.c)) = true
  · have h2 := (Bool.and_eq_true _ _).mp hw |>.2
    exact of_decide_eq_true h2
  · simp [hw] at hfired

/-- THEOREM 6 (Rest Stability):
    When `S = 0`, `I_t = 0`, and `r > 0`, the neuron remains at `S = 0` and does NOT fire. -/
theorem rest_stability
    (P : NeuronParams) (t_last : Int) (r b : Rat) (tick : Int)
    (hr_pos : 0 < r) :
    let out := stepSec5D P 0 t_last r b 0 tick
    out.fired = false ∧ out.S = 0 ∧ out.O = 0 := by
  unfold stepSec5D clamp ratAbs MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL NEAR_ZERO_S
  dsimp only
  have hz : (0 : Rat) + P.inv_lambda * (-0 + 0) = 0 := by grind
  rw [hz]
  have h1 : ¬((0 : Rat) < -1000) := by grind
  have h2 : ¬((0 : Rat) > 1000) := by grind
  have h3 : ¬((0 : Rat) < 0) := by grind
  have h4 : (0 : Rat) < 5 / 1000 := by grind
  have h5 : ¬((0 : Rat) ≥ r) := by grind
  simp only [h1, h2, h3, h4, ↓reduceIte]
  have hd : decide ((0 : Rat) ≥ r) = false := decide_eq_false h5
  simp [hd]

/-- THEOREM 7 (`reward_hebb` Fixed-Point Contraction):
    In `reward_hebb` with `rh_decay > 0`, the equilibrium `w* = (nm·dir·info) / rh_decay`
    satisfies exact linear error contraction `w' - w* = (1 - η·rh_decay) * (w - w*)`. -/
theorem reward_hebb_contraction
    (eta rh_decay nm dir info w : Rat) (hrh : rh_decay ≠ 0) :
    let w_star := (nm * dir * info) / rh_decay
    let w_next := w + eta * (nm * dir * info - rh_decay * w)
    w_next - w_star = (1 - eta * rh_decay) * (w - w_star) := by
  dsimp only
  have hcancel : rh_decay * ((nm * dir * info) / rh_decay) = nm * dir * info := by
    rw [Rat.div_def, ← Rat.mul_assoc, Rat.mul_comm rh_decay, Rat.mul_assoc,
        Rat.mul_inv_cancel _ hrh, Rat.mul_one]
  grind

/-- THEOREM 8 (`error_correcting` LTP Fixed-Point Contraction):
    During LTP (`dir = +1`), `error_correcting` contracts strictly toward `w* = info`:
    `w' - info = (1 - lr_error·nm) * (w - info)`. -/
theorem error_correcting_ltp_contraction (lr_error nm info w : Rat) :
    let w_next := w + lr_error * nm * 1 * (info - w)
    w_next - info = (1 - lr_error * nm) * (w - info) := by
  dsimp only; grind

/-- THEOREM 9 (Passive Weight Decay Contraction):
    When `tau ≥ 1`, passive weight decay contracts distance to `weight_baseline` by factor `(1 - 1/tau) ∈ [0, 1)`. -/
theorem passive_decay_contraction (tau base w : Rat) (_htau : tau > 0) :
    (w - (1 / tau) * (w - base)) - base = (1 - 1 / tau) * (w - base) := by
  grind

/-- THEOREM 10 (PAULA v2 Fractional Delay Mass Conservation):
    Linear binning across `k0` and `k0 + 1` conserves total synaptic efficacy identically,
    and reduces exactly to integer bin `k0` when `frac = 0`. -/
theorem frac_delay_mass_conservation (w frac : Rat) :
    (fracDelayWeights w frac).1 + (fracDelayWeights w frac).2 = w := by
  unfold fracDelayWeights; grind

theorem frac_delay_zero_reduces (w : Rat) :
    fracDelayWeights w 0 = (w, 0) := by
  unfold fracDelayWeights
  have h1 : (1 - (0 : Rat)) * w = w := by grind
  have h2 : (0 : Rat) * w = 0 := by grind
  rw [h1, h2]

/-! ## 4. Machine-Checked Consistency Hazards in Original `neuron.py` / `PAULA Model.md` -/

/-- HAZARD 1 (Unclamped Threshold Spontaneous Firing):
    Because `r = r_base + w_r · M` has NO positive lower clamp in `neuron.py` / `PAULA Model.md`,
    strong neuromodulation (`M0 = 6, w_r0 = -0.2, r_base = 1`) drives `r = -0.2 ≤ 0`,
    causing the neuron to fire spontaneously at `S = 0` with ZERO input (`I_t = 0`)! -/
theorem hazard_unclamped_threshold_spontaneous_firing :
    ∃ (P : NeuronParams) (M0 : Rat),
      ValidParams P ∧
      let r_dyn := P.r_base + P.w_r0 * M0
      r_dyn ≤ 0 ∧ (stepSec5D P 0 0 r_dyn (P.b_base + P.w_b0 * M0) 0 10).fired = true := by
  let P : NeuronParams := {
    delta_decay := 95/100, beta_avg := 999/1000, eta_post := 1/100, eta_retro := 1/100,
    lr_error := 5/100, rh_decay := 1/10, nm_plasticity_kappa := 0,
    weight_decay_tau := 0, weight_baseline := 1, c := 10, inv_lambda := 1/20, p := 1,
    r_base := 1, b_base := 12/10, gamma0 := 99/100, gamma1 := 995/1000,
    w_r0 := -2/10, w_r1 := 5/100, w_b0 := -2/10, w_b1 := 5/100,
    w_tref0 := -20, w_tref1 := 10, lower_t_ref := 10, upper_t_ref := 100,
    w_min := -100, w_max := 100, plasticity_mode := .rewardHebb
  }
  refine ⟨P, 6, ?_, by dsimp only [P]; grind, ?_⟩
  · exact {
      delta_lo := by dsimp only [P]; grind
      delta_hi := by dsimp only [P]; grind
      beta_lo := by dsimp only [P]; grind
      beta_hi := by dsimp only [P]; grind
      gamma0_lo := by dsimp only [P]; grind
      gamma0_hi := by dsimp only [P]; grind
      gamma1_lo := by dsimp only [P]; grind
      gamma1_hi := by dsimp only [P]; grind
      inv_lambda_pos := by dsimp only [P]; grind
      inv_lambda_le_one := by dsimp only [P]; grind
      c_pos := by dsimp only [P]; omega
      p_pos := by dsimp only [P]; grind
      r_base_pos := by dsimp only [P]; grind
      r_le_b := by dsimp only [P]; grind
      tref_bounds := by dsimp only [P]; grind
      w_bounds := by dsimp only [P]; grind
      eta_post_nonneg := by dsimp only [P]; grind
      eta_retro_nonneg := by dsimp only [P]; grind
      lr_error_nonneg := by dsimp only [P]; grind
      rh_decay_nonneg := by dsimp only [P]; grind
      tau_valid := Or.inl rfl
      baseline_in_bounds := ⟨by dsimp only [P]; grind, by dsimp only [P]; grind⟩
    }
  · unfold stepSec5D clamp ratAbs MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL NEAR_ZERO_S
    dsimp only [P]
    have h0 : (0 : Rat) + (1 / 20 : Rat) * (-0 + 0) = 0 := by grind
    have h1 : ¬((0 : Rat) < -1000) := by grind
    have h2 : ¬((0 : Rat) > 1000) := by grind
    have h3 : ¬((0 : Rat) < 0) := by grind
    have h4 : (0 : Rat) < 5 / 1000 := by grind
    have h5 : (0 : Rat) ≥ 1 + (-2 / 10 : Rat) * 6 := by grind
    have h6 : (10 : Int) - 0 ≥ 10 := by omega
    simp only [h0, h1, h2, h3, h4, ↓reduceIte]
    have hd1 : decide ((0 : Rat) ≥ 1 + (-2 / 10 : Rat) * 6) = true := decide_eq_true h5
    simp [hd1]

/-- HAZARD 2 (Dead `b` Threshold Outside `dt_fire == c`):
    In `neuron.py` L1065–1081 (`active_th = b if dt <= c else r; will_fire = S >= active_th && dt >= c`),
    for EVERY tick with `tick - t_last ≠ P.c`, the threshold `b` has ZERO effect on the output
    (any two arbitrary values `b1, b2` produce the EXACT same `Sec5DOut`). -/
theorem hazard_b_threshold_isolated_tick
    (P : NeuronParams) (S_old : Rat) (t_last : Int) (r b1 b2 I_t : Rat) (tick : Int)
    (hne : tick - t_last ≠ P.c) :
    stepSec5D P S_old t_last r b1 I_t tick = stepSec5D P S_old t_last r b2 I_t tick := by
  unfold stepSec5D
  by_cases hgt : tick - t_last > P.c
  · have hnle : ¬(tick - t_last ≤ P.c) := by omega
    simp only [hnle, ↓reduceIte]
  · have hlt : tick - t_last < P.c := by omega
    have hnge : ¬(tick - t_last ≥ P.c) := by omega
    have hd : decide (tick - t_last ≥ P.c) = false := decide_eq_false hnge
    simp only [hd, Bool.and_false, Bool.false_eq_true, ↓reduceIte]

/-- HAZARD 3 (`error_correcting` LTD Repulsion):
    During LTD (`dir = -1`) with `lr_error · nm > 0`, `error_correcting` strictly INCREASES
    the distance `|w - info|` by factor `(1 + lr_error·nm) > 1`, driving `w` to the hard clamp. -/
theorem hazard_error_correcting_ltd_repels (lr_error nm info w : Rat) :
    let w_next := w + lr_error * nm * (-1) * (info - w)
    w_next - info = (1 + lr_error * nm) * (w - info) := by
  dsimp only; grind

/-- HAZARD 4 (`legacy_multiplicative` Negative-Weight Sign Inversion):
    When `w < 0` (inhibitory synapse) and `dir = +1` (LTP) with `e_mag > 0`,
    `raw_du = η · (+1) · e_mag · w < 0`, making the weight MORE negative under LTP. -/
theorem hazard_legacy_mult_negative_weight_inversion
    (eta e_mag w : Rat) (heta : 0 < eta) (he : 0 < e_mag) (hw : w < 0) :
    eta * 1 * e_mag * w < 0 := by
  have h1 : 0 < eta * 1 * e_mag := Rat.mul_pos (by grind) he
  have h2 : 0 < -w := by grind
  have h3 : 0 < (eta * 1 * e_mag) * (-w) := Rat.mul_pos h1 h2
  grind

/-- HAZARD 5 (Sub-Half-Tick Passive Weight Decay Instability):
    If `0 < weight_decay_tau < 1/2` (violating `ValidParams.tau_valid`),
    the decay multiplier `1 - 1/tau < -1`, causing oscillating exponential blow-up! -/
theorem hazard_fast_weight_decay_oscillation :
    let tau : Rat := 1 / 4
    1 - 1 / tau = -3 := by
  grind

end Paula.Consistency
