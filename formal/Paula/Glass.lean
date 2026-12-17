import Paula.Mirror

/-! A7. Exact rational obligations for the optical doublet and its consumer.
The 24-tick pacemaker, readiness bound, geometry, and sensory input are
assumptions. None of these results identifies an arm from an observation. -/
namespace Paula.Glass
open Paula.Mirror

theorem age (q i : Nat) (hi : 9 ≤ i ∧ i ≤ 32) :
    538 ≤ (168-i)*4-6 ∧ (168-i)*4-6 ≤ 630 ∧
    q+168+149 ≤ q+i+308 := by omega

theorem packet (p d : Nat) (hd : d < 23) :
    p+3+1+1+1+1 = p+7 ∧
    p+7+1+d ≤ p+30 ∧ p+30 < p+24+8 ∧
    p+14*24+7+1+d+2 ≤ p+368 ∧ p+4*24+32 < p+149 := by omega

theorem write (v : Rat) :
    (35:Rat)/64 ≤ 7/8*v ↔ 5/8 ≤ v := by grind

theorem survive (v : Rat) :
    35/64 ≤ trust v 0 ↔ 5/7 ≤ v := by
  unfold trust Paula.Revisit.update
  grind

theorem lineage :
    5/8 ≤ repeatReport 2 (1/2) 1 ∧ repeatReport 2 (1/2) 1 < 5/7 ∧
    5/7 ≤ repeatReport 3 (1/2) 1 ∧
    trust (repeatReport 2 (1/2) 1) 0 < 35/64 ∧
    35/64 ≤ trust (repeatReport 3 (1/2) 1) 0 ∧
    35/64 ≤ trust (1/2) 1 := by decide +kernel

theorem absence (y a : Nat) (hy : y = 0 ∨ y = 1) (ha : a ≤ 1) :
    (5*y + (1-y)*a + 1 ≥ 5*y + 2 ↔ y = 0 ∧ a = 1) ∧
    (5*y + 1 < 5*y + 2) ∧ a < 2 := by
  rcases hy with h | h <;> subst y <;> simp <;> omega

theorem lifetime :
    (1:Rat)/1024 ≤ 1/512 * (511/512:Rat)^337 ∧
    1/512 * (511/512:Rat)^361 < 1/1024 := by decide +kernel

theorem coincidence (t f a b : Nat) (ht : t ≤ 1) (hf : f ≤ 1) :
    (t + f ≥ 2 + a + b ↔ t = 1 ∧ f = 1 ∧ a = 0 ∧ b = 0) := by omega

def gain (d c : Rat) := 2*d*c - d*d

theorem causal (d c : Rat) : gain d c = c*c - (c-d)*(c-d) := by
  unfold gain
  grind

theorem crossed (u v a b : Rat) :
    gain u a + gain v b - gain u b - gain v a = 2*(u-v)*(a-b) := by
  unfold gain
  grind

theorem equalImages (u a b : Rat) :
    gain u a + gain u b - gain u b - gain u a = 0 := by grind

end Paula.Glass
