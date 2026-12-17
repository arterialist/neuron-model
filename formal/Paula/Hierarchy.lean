import Paula.Doublet

/-! Local associative induction at a PAULA recipient. All receipt and
    eligibility conditions must be checked separately on the wired graph.
    The last results concern integer distal discharges with unit couplings. -/
namespace Paula.Hierarchy
open Paula Paula.Doublet

def box (x : Rat) := clamp x (-1/2) (1/2)
def signed (x : Rat) := x = -1 ∨ x = 1

theorem short_window (n rate : Rat) (hn : 2 ≤ n) :
    clamp (n - (n-2)*clamp rate 0 1 + (-n)*1) 2 n = 2 := by
  have := Rat.mul_nonneg (show 0 ≤ n-2 by grind)
    (show 0 ≤ clamp rate 0 1 by unfold clamp; grind)
  unfold clamp at *
  grind

theorem neutral (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (w d : Rat) (hw : 0 ≤ w ∧ w ≤ 1) :
    stepPlasticityWeight P (nmFactor 1 (-1) 0) d 1 0 w = w := by
  have hm : nmFactor 1 (-1) 0 = 0 := by unfold nmFactor ratMax; grind
  simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, hz, hm,
     ite_eq_left (show (1:Rat) > 0 by decide)]
  unfold clamp
  grind

theorem up (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (a d : Rat) :
    stepPlasticityWeight P (nmFactor 1 1 1) d 1 0 (1/2+a) =
    1/2+box (a+P.eta_post*d) := by
  have hm : nmFactor 1 1 1 = 1 := by unfold nmFactor ratMax; grind
  simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, hz, hm,
     ite_eq_left (show (1:Rat) > 0 by decide)]
  unfold box clamp
  grind

theorem down (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (a d : Rat) :
    stepPlasticityWeight P (nmFactor 1 1 1) (-d) 1 0 (1/2-a) =
    1/2-box (a+P.eta_post*d) := by
  rw [show (1/2-a) = 1/2+(-a) by grind, up P h hz]
  unfold box clamp
  grind

theorem override (k i : Rat) (hk : 1 ≤ k ∧ k ≤ 1024) (hi : -k/2 ≤ i ∧ i ≤ k/2) :
    let r := 1/1024 + (k/2+1)
    clamp i (-1000) 1000 < r ∧ r ≤ clamp (i+k+2) (-1000) 1000 := by
  unfold clamp
  grind

def swing (a e : Rat) := box (a+e) - box (a-e)

theorem span (a e : Rat) (ha : -1/2 ≤ a ∧ a ≤ 1/2) (he : 0 ≤ e ∧ e ≤ 1/2) :
    e ≤ swing a e ∧ swing a e ≤ 2*e := by
  unfold swing box clamp
  simp only [ite_eq_right (show ¬a+e < -1/2 by grind), ite_eq_right (show ¬1/2 < a-e by grind)]
  split <;> split <;> grind

theorem transfer (a e d x u r : Rat) (hd : signed d) (hx : signed x) (hu : signed u) :
    d * (box (a+e*d*u)*r - box (a+e*d*x)*r) =
      if x = u then 0 else swing a e * u * r := by
  unfold signed at *
  unfold swing
  rcases hd with h|h <;> rcases hx with j|j <;> rcases hu with k|k <;>
    subst d x u <;> grind

theorem changeOfQuery (p q x v : Rat) :
    q*v - p*x = (q-p)*x + q*(v-x) := by grind

def gain : List Rat → Rat → Rat
  | [], _ => 0
  | a::as, e => swing a e + gain as e

theorem total (xs : List Rat) (e : Rat) (he : 0 ≤ e ∧ e ≤ 1/2)
    (ha : ∀ a ∈ xs, -1/2 ≤ a ∧ a ≤ 1/2) :
    e * (xs.length : Rat) ≤ gain xs e ∧ gain xs e ≤ 2*e*(xs.length : Rat) := by
  induction xs with
  | nil => simp [gain]
  | cons a as ih =>
    have := span a e (ha a (by simp)) he
    have h := ih (fun b hb => ha b (by simp [hb]))
    simp [gain]
    grind

def feed (b q o : Int) : Int :=
  (if b+o ≥ q then 1 else 0) - (if -b+o ≥ q then 1 else 0)

theorem band (b q : Int) (hq : 2 ≤ q) :
    (feed b q 1 ≠ feed b q 0) ↔ b=q-1 ∨ -b=q-1 := by
  unfold feed
  split <;> split <;> split <;> split <;> omega

theorem invisible (b : Int) (even : ∃ n, b = 2*n) :
    feed b 2 1 = feed b 2 0 := by
  obtain ⟨n,hn⟩ := even
  have := band b 2 (by decide)
  omega

theorem balanced (p m k j : Int) (h : p+m=2*k-2*j) :
    feed (p-m) 2 1 = feed (p-m) 2 0 :=
  invisible _ ⟨p-k+j, by omega⟩

theorem release (b : Int) (positive : b = 1 ∨ b = -1) :
    feed b 2 0 = 0 ∧ feed b 2 1 = b := by
  unfold feed
  grind

theorem selfLag (x y : Int) (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) :
    (2*x-1)*(y-x) = if x=y then 0 else -1 := by grind

end Paula.Hierarchy
