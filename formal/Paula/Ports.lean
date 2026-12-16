import Paula.Peak

/-! The assigned contact count changes the dynamic window even for
    unexpressed projections. Conditional on the 44-tick rate envelope. -/
namespace Paula.Ports

open Paula.Peak

def window (B r : Rat) := B - (B-2)*r

def pastBound : Rat := (1 + 7/8 + (7/8)^2) / (8 * (1-(7/8)^(44:Nat)))

theorem upper_rate : pastBound ≤ 1/3 := by decide +kernel

/-- Finite geometric upper bound added over one more whole period.
    The input assumption is the worst-case contribution from three spikes.
    Verification of that schedule is a separate obligation. -/
theorem sustain (r s : Rat) (h : r ≤ pastBound) (hs : s ≤ (1+7/8+(7/8)^2)/8) :
    r * (7/8)^(44:Nat) + s ≤ pastBound := by
  have he : pastBound * (7/8)^(44:Nat) + (1+7/8+(7/8)^2)/8 = pastBound := by decide +kernel
  have hi := Rat.mul_nonneg (show 0 ≤ pastBound-r by grind)
    (show (0:Rat) ≤ (7/8)^(44:Nat) by decide +kernel)
  grind

set_option maxRecDepth 16384 in
set_option maxHeartbeats 4000000 in
theorem margins :
    ∀ i : Fin 40, let g := i.val + 2
      ((g : Rat) - 1) * (1/3 * decayed g) < 1 := by
  decide +kernel

/-- The allocated fan-in sets the boundary for a last spike due to the
    repeated read. The rate envelope is independent of the contact count. -/
theorem threshold (B g : Nat) (hb : 3 ≤ B) (hg : 2 ≤ g ∧ g ≤ 41)
    (r : Rat) (hr : 1/8 ≤ r ∧ r ≤ pastBound) :
    (g : Rat) ≤ window (B : Rat) (r * decayed g) ↔ g < B := by
  have hm := margins ⟨g-2, by omega⟩
  have hp := endpoints ⟨g-2, by omega⟩
  simp only [Nat.sub_add_cancel hg.1] at hm hp
  have hr' : r ≤ 1/3 := by have := upper_rate; grind
  have hr0 := Rat.mul_pos (show 0 < r by grind) hp.1
  have hm' := Rat.mul_nonneg (show 0 ≤ 1/3-r by grind) (show 0 ≤ decayed g by grind)
  have he : r * decayed g ≤ 1 := by grind
  have h2 : 2 < (B : Rat) := by exact_mod_cast (show 2 < B by omega)
  unfold window
  constructor
  · intro h
    have hu := Rat.mul_pos (show 0 < (B : Rat) - 2 by grind) hr0
    have : (g : Rat) < (B : Rat) := by grind
    exact_mod_cast this
  · intro h
    have hbg : (g : Rat) + 1 ≤ (B : Rat) := by exact_mod_cast (show g+1 ≤ B by omega)
    have hx : 2 ≤ (g : Rat) := by exact_mod_cast hg.1
    have h0 := Rat.mul_nonneg (show 0 ≤ (g : Rat)-1 by grind)
      (show 0 ≤ 1/3 * decayed g - r * decayed g by grind)
    have h1 := Rat.mul_nonneg (show 0 ≤ (B : Rat) - (g : Rat) - 1 by grind)
      (show 0 ≤ 1 - r * decayed g by grind)
    grind

/-- An earlier isolated ON cannot reverse the next OFF update if B ≤ 44
    and the rate is strictly positive. -/
theorem prior_safe (B r : Rat) (hb : 3 ≤ B ∧ B ≤ 44) (hr : 0 < r) :
    window B r < 44 := by
  have := Rat.mul_pos (show 0 < B-2 by grind) hr
  unfold window
  grind

theorem prior_counterexample :
    window 44 (1/8 * decayed 44) < 44 ∧ 44 ≤ window 45 (1/8 * decayed 44) := by
  decide +kernel

end Paula.Ports
