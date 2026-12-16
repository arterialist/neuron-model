import Paula.Doublet

/-! A conditional proof of the rate-pooling arithmetic. Event timing, contact
    delivery, phase exclusion, intact clipping bounds and membership of each
    population are checked against the executable separately. D and V sum
    integer contributions across a fixed set of other afferents and times. -/
namespace Paula.Pooling

def oddBank : Nat → Nat
  | 0 => 0
  | j+1 => oddBank j + (2*j+1)

theorem squared (j : Nat) : oddBank j = j*j := by
  induction j with
  | zero => rfl
  | succ j ih => rw [oddBank, ih]; grind

def advantage (y s f : Int) := (s-y)*(s-y) - (f-y)*(f-y)
def spread (s f : Int) := (f-s)*(f-s)

theorem signed_current (y s f : Int) :
    s*s - f*f + 2*y*(f-s) = advantage y s f := by
  unfold advantage
  grind

/-- Improvement relative to slow, multiplied by 16. Positive means better. -/
def gain (d v i : Int) : Int := 4*i*d + i*(4-i)*v

theorem square_contrast (y s f i : Int) :
    16*(s-y)*(s-y) - ((4-i)*s+i*f-4*y)*((4-i)*s+i*f-4*y)
      = gain (advantage y s f) (spread s f) i := by
  unfold advantage spread gain
  grind

theorem additive (d₁ d₂ v₁ v₂ i : Int) :
    gain (d₁+d₂) (v₁+v₂) i = gain d₁ v₁ i + gain d₂ v₂ i := by
  unfold gain
  grind

theorem increment (d v i : Int) :
    gain d v (i+1) - gain d v i = 4*d+(3-2*i)*v := by
  unfold gain
  grind

def vote (d v : Int) : Int :=
  (if 4*d + 3*v > 0 then 1 else 0) +
  (if 4*d + v > 0 then 1 else 0) +
  (if 4*d - v > 0 then 1 else 0) +
  (if 4*d - 3*v > 0 then 1 else 0)

theorem range (d v : Int) : 0 ≤ vote d v ∧ vote d v ≤ 4 := by
  unfold vote
  grind

/-- The population chooses the least fast coefficient among all maximizers,
    including zero at complete indifference. -/
theorem optimal (d v i : Int) (hv : 0 ≤ v) (hi : 0 ≤ i ∧ i ≤ 4) :
    gain d v i ≤ gain d v (vote d v) ∧
    (gain d v i = gain d v (vote d v) → vote d v ≤ i) := by
  have pieces : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 := by omega
  unfold gain vote
  rcases pieces with rfl | rfl | rfl | rfl | rfl <;> grind

/-- Two two-observation banks have equal signed advantage but different
    disagreement, so a selector seeing only the advantage cannot copy both. -/
theorem different :
    let da := advantage 0 1 0 + advantage 0 0 0
    let va := spread 1 0 + spread 0 0
    let db := advantage 0 1 2 + advantage 0 2 0
    let vb := spread 1 2 + spread 2 0
    da = db ∧ va = 1 ∧ vb = 5 ∧ vote da va = 4 ∧ vote db vb = 2 := by
  decide

theorem slow_compensation :
    (1 - (511/65536 : Rat) * (256/511))^(1+1 : Nat) = 1 - 511/65536 := by
  grind

/-- Relative to a reference fraction on the same recipient forecast pair. -/
theorem regret (d v a p : Rat) :
    (a*d+a*(1-a)*v) - (p*d+p*(1-p)*v)
      = (a-p)*d + a*(1-a)*v - p*(1-p)*v := by
  grind

end Paula.Pooling
