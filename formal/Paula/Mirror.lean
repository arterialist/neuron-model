import Paula.Revisit

/-! A6. These are conditional circuit facts. They do not imply a bank has
    an active causal connection to a particular actuator, or that a particular
    movement reaches threshold. See the separate MuJoCo intervention study. -/
namespace Paula.Mirror
open Paula.Revisit

theorem timing (q : Nat) :
    q+4+31 = q+34+1 ∧ q+35+60+60+14 = q+168+1 ∧
    q+168+3+1+1 = q+168+5 ∧ q+168+3+2+1 = q+168+6 ∧
    q+168+3+4 = q+168+7 ∧ q+168+7+22 = q+168+24+5 := by omega

theorem latent_time (i : Nat) (hi : 9 ≤ i ∧ i ≤ 32) :
    542 ≤ (168-i)*4-2 ∧ (168-i)*4-2 ≤ 634 ∧
    168+24+5 < i+308 := by omega

theorem opposed (p n y z : Rat) (hp : p+n ≤ 1) (hy : y+z ≤ 1) :
    update (1/4) p y + update (1/4) n z ≤ 1 := by
  unfold update
  grind

theorem unique (p n : Rat) (h : p+n ≤ 1) :
    ¬(9/16 ≤ p ∧ 9/16 ≤ n) := by grind

theorem majority (hits misses : Nat) (h : 0 < hits+misses ∧ hits+misses ≤ 2) :
    misses < hits ↔ misses = 0 := by omega

def trust (state y : Rat) : Rat := update (1/8) state y

theorem first :
    1/2 < (9:Rat)/16 ∧ trust (1/2) 1 = 79/128 ∧
    trust (1/2) 0 = 49/128 ∧ trust (1/2) 0 < 9/16 ∧ 9/16 ≤ trust (1/2) 1 ∧
    trust (trust (1/2) 0) 1 < 9/16 := by decide +kernel

def repeatReport : Nat → Rat → Rat → Rat
  | 0, x, _ => x
  | n+1, x, y => trust (repeatReport n x y) y

theorem loss (p : Rat) (h : p ≤ 1) : repeatReport 3 p 0 < 9/16 := by
  simp only [repeatReport, trust, update]
  grind

theorem recovery (p : Rat) (h : 0 ≤ p) : 9/16 ≤ repeatReport 4 p 1 := by
  simp only [repeatReport, trust, update]
  grind

theorem sharp :
    9/16 ≤ repeatReport 2 1 0 ∧ repeatReport 3 0 1 < 9/16 := by decide +kernel

theorem contracts (v t y : Rat) :
    trust v y - trust t y = (49/64)*(v-t) := by
  unfold trust update
  grind

def route (pos neg aimPlus aimMinus valid : Bool) : Bool :=
  valid && ((pos && aimPlus) || (neg && aimMinus))

theorem equivalent_swaps (p n i j v : Bool) :
    route n p i j v = route p n j i v := by
  cases p <;> cases n <;> cases i <;> cases j <;> cases v <;> decide

theorem facilitate (p : Nat) :
    (160 ≤ p + 96 ↔ 64 ≤ p) ∧
    (64 ≤ p → p ≤ 77 → p < 160 ∧ 160 ≤ p + 96) := by omega

end Paula.Mirror
