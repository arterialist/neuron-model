import Paula.Consistency

/-! A destructive read and a second activation of the same synapse.
    These are conditional local results. They do not assume a circuit
    implements the required event timing or a particular stimulus law. -/
namespace Paula.Doublet

open Paula Paula.Consistency

structure UnitHebb (P : NeuronParams) : Prop where
  mode : P.plasticity_mode = .rewardHebb
  lo : P.w_min = 0
  hi : P.w_max = 1
  rate : 0 ≤ P.eta_post ∧ P.eta_post ≤ 1
  retain : 0 ≤ 1 - P.eta_post * P.rh_decay ∧ 1 - P.eta_post * P.rh_decay ≤ 1

/-- Local contraction when the first modulator cancels potentiation.
    The weight used for the outgoing dendritic signal is the pre-update weight. -/
theorem read (P : NeuronParams) (h : UnitHebb P) (d w : Rat) (hw : 0 ≤ w ∧ w ≤ 1) :
    stepPlasticityWeight P (nmFactor 1 0 1) d 1 0 w =
      (1 - P.eta_post * P.rh_decay) * w := by
  have hm : nmFactor 1 0 1 = 0 := by unfold nmFactor ratMax; grind
  have hb := convex_comb_bounds _ w 0 0 1 h.retain.1 h.retain.2 hw.1 hw.2 (by decide) (by decide)
  simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, hm, ite_eq_left (show (1:Rat) > 0 by decide)]
  rw [clamp_of_mem] <;> grind

/-- Repeated readout attenuates the stored value even with zero Hebbian drive. -/
def reads (P : NeuronParams) (d w : Rat) : Nat → Rat
  | 0 => w
  | n + 1 => stepPlasticityWeight P (nmFactor 1 0 1) d 1 0 (reads P d w n)

theorem repeated_read (P : NeuronParams) (h : UnitHebb P)
    (d w : Rat) (hw : 0 ≤ w ∧ w ≤ 1) (n : Nat) :
    reads P d w n = (1 - P.eta_post * P.rh_decay)^n * w ∧
      0 ≤ reads P d w n ∧ reads P d w n ≤ 1 := by
  induction n with
  | zero => simp [reads, hw]
  | succ n ih =>
    have hb := convex_comb_bounds _ (reads P d w n) 0 0 1 h.retain.1 h.retain.2
      ih.2.1 ih.2.2 (by decide) (by decide)
    rw [reads, read P h d _ ih.2, Rat.pow_succ]
    grind

/-- One outcome after n reads. When retention is compensated, the clamp is
    inactive and the update is an exact exponential moving average. -/
theorem compensated (P : NeuronParams) (h : UnitHebb P)
    (dr dt w y : Rat) (hw : 0 ≤ w ∧ w ≤ 1) (hy : 0 ≤ y ∧ y ≤ 1)
    (n : Nat) (hc : (1 - P.eta_post * P.rh_decay)^(n+1) = 1 - P.eta_post)
    (hd : nmFactor 1 y 1 * dt = y) :
    stepPlasticityWeight P (nmFactor 1 y 1) dt 1 0 (reads P dr w n) =
      (1 - P.eta_post) * w + P.eta_post * y := by
  have hb := convex_comb_bounds _ y w 0 1 h.rate.1 h.rate.2 hy.1 hy.2 hw.1 hw.2
  rw [Rat.pow_succ] at hc
  simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, ite_eq_left (show (1:Rat) > 0 by decide),
    (repeated_read P h dr w hw n).1, hd]
  have hid : ∀ x : Rat, x + P.eta_post * (y - P.rh_decay * x) =
      (1 - P.eta_post * P.rh_decay) * x + P.eta_post * y := by intro x; grind
  rw [Rat.mul_one, hid, ← Rat.mul_assoc, Rat.mul_comm (1 - P.eta_post * P.rh_decay), hc]
  exact clamp_of_mem _ _ _ (by grind) (by grind)

/-- The dyadic pair used for one read and one echo. -/
theorem example_pair :
    (1 - (31/256 : Rat) * (16/31))^(1+1 : Nat) = 1 - 31/256 := by grind

end Paula.Doublet
