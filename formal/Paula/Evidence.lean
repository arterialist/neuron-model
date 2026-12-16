import Paula.Doublet

/-! Exact, conditional one-step claims for PAULA evidence contacts.
The hypotheses include matched timing of signed teaching, no clipping
of context weights and a neutral read. Neither the hardware resolution
nor a spike sequence of an arbitrary graph follows from these lemmas. -/
namespace Paula.Evidence

open Paula Paula.Consistency Paula.Doublet

def code (eta q k n : Rat) := 1/2 + eta * (k + 1/2 - q * (n+1))

theorem bound {eta q k n : Rat} (he : 0 ≤ eta) (hq : 0 ≤ q ∧ q ≤ 1)
    (hk : 0 ≤ k ∧ k ≤ n) (hcap : eta * (n+1) ≤ 1/2) :
    0 ≤ code eta q k n ∧ code eta q k n ≤ 1 := by
  have h0 := Rat.mul_nonneg hq.1 (show 0 ≤ n+1 by grind)
  have h1 := Rat.mul_nonneg (show 0 ≤ 1-q by grind) (show 0 ≤ n+1 by grind)
  have h2 := Rat.mul_nonneg he (show 0 ≤ (n+1) - (k + 1/2 - q*(n+1)) by grind)
  have h3 := Rat.mul_nonneg he (show 0 ≤ (n+1) + (k + 1/2 - q*(n+1)) by grind)
  unfold code
  grind

/-- Threshold crossing is the KT comparison after cross multiplication. -/
theorem comparison {eta q k n : Rat} (he : 0 < eta) :
    1/2 ≤ code eta q k n ↔ q * (n+1) ≤ k + 1/2 := by
  unfold code
  constructor
  · intro h
    by_cases hd : q * (n+1) ≤ k + 1/2
    · exact hd
    have := Rat.mul_pos he (show 0 < q*(n+1) - (k+1/2) by grind)
    grind
  · intro h
    have := Rat.mul_nonneg (show 0 ≤ eta by grind) (show 0 ≤ k+1/2 - q*(n+1) by grind)
    grind

theorem neutral (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (d w : Rat) (hw : 0 ≤ w ∧ w ≤ 1) (r : Nat) :
    reads P d w r = w := by
  induction r with
  | zero => rfl
  | succ r ih => rw [reads, ih, read P h _ _ hw, hz]; grind

/-- The ON and OFF instructor projections have different efficacy.
    The sign is supplied by the postsynaptic learning window. -/
def instruct (P : NeuronParams) (q w : Rat) (on : Bool) : Rat :=
  stepPlasticityWeight P (nmFactor 1 (if on then 1-q else q) 1)
    (if on then 1 else -1) 1 0 w

theorem update (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (q k n : Rat) (hq : 0 ≤ q ∧ q ≤ 1) (on : Bool)
    (hb : let w := code P.eta_post q (k + if on then 1 else 0) (n+1)
          0 ≤ w ∧ w ≤ 1) :
    instruct P q (code P.eta_post q k n) on =
      code P.eta_post q (k + if on then 1 else 0) (n+1) := by
  have hi : nmFactor 1 (1-q) 1 = 1-q := by unfold nmFactor ratMax; grind
  have ho : nmFactor 1 q 1 = q := by unfold nmFactor ratMax; grind
  cases on <;>
    simp only [instruct, stepPlasticityWeight, h.mode, h.lo, h.hi, hz, hi, ho,
      Bool.false_eq_true, ↓reduceIte, ite_eq_left (show (1:Rat) > 0 by decide)] <;>
    rw [clamp_of_mem] <;> unfold code at * <;> grind

theorem sign_error (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (q w : Rat) (hq : 0 ≤ q ∧ q ≤ 1)
    (hlo : 0 ≤ w - P.eta_post * q) (hhi : w + P.eta_post * q ≤ 1) :
    stepPlasticityWeight P (nmFactor 1 q 1) 1 1 0 w - instruct P q w false =
      2 * P.eta_post * q := by
  have ho : nmFactor 1 q 1 = q := by unfold nmFactor ratMax; grind
  have hp := Rat.mul_nonneg h.rate.1 hq.1
  simp only [instruct, stepPlasticityWeight, h.mode, h.lo, h.hi, hz, ho,
    Bool.false_eq_true, ↓reduceIte, ite_eq_left (show (1:Rat) > 0 by decide)]
  rw [clamp_of_mem, clamp_of_mem] <;> grind

end Paula.Evidence
