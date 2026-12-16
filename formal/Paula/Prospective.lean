import Paula.Evidence

/-! Saturated comparator evidence. A query has zero gain. The next
    selected write can saturate and retains only bounded evidence. -/
namespace Paula.Prospective
open Paula Paula.Evidence Paula.Doublet

theorem selected (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (q w : Rat) (hq : 0 ≤ q ∧ q ≤ 1) (on : Bool) :
    instruct P q w on =
      clamp (w + P.eta_post * ((if on then 1 else 0) - q)) 0 1 := by
  have hi : nmFactor 1 (1-q) 1 = 1-q := by unfold nmFactor ratMax; grind
  have ho : nmFactor 1 q 1 = q := by unfold nmFactor ratMax; grind
  cases on <;>
    simp only [instruct, stepPlasticityWeight, h.mode, h.lo, h.hi, hz, hi, ho,
      Bool.false_eq_true, ↓reduceIte, ite_eq_left (show (1:Rat) > 0 by decide)] <;> grind

theorem ordered (eta x w v q r : Rat) (he : 0 ≤ eta) (hq : q ≤ r) (hw : v ≤ w) :
    clamp (v + eta * (x-r)) 0 1 ≤ clamp (w + eta * (x-q)) 0 1 := by
  have := Rat.mul_nonneg he (show 0 ≤ r-q by grind)
  unfold clamp
  grind

theorem protected_read (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (d w : Rat) (hw : 0 ≤ w ∧ w ≤ 1) :
    stepPlasticityWeight P (nmFactor 1 0 1) d 1 0 w = w := by
  rw [read P h _ _ hw, hz]
  grind

end Paula.Prospective
