import Paula.Mirror

/-! Paired replay. The identity of the powered wire is not a neural input.
    These lemmas are conditional on deterministic dynamics, synchronized
    initial states and exact sensory transcripts. -/

namespace Paula.Counterfactual

variable {S X U : Type}

def consume (step : S → X → S) (s : S) (xs : List X) : S := xs.foldl step s

theorem sameChoice (step : S → X → S) (read : S → U) (s₁ s₂ : S)
    (x₁ x₂ : List X) (hs : s₁ = s₂) (hx : x₁ = x₂) :
    read (consume step s₁ x₁) = read (consume step s₂ x₂) := by
  rw [hs, hx]

theorem noDoubleHit (choice a b : U) (opp : a ≠ b) :
    ¬ (choice = a ∧ choice = b) := by
  intro pair
  exact opp (pair.left.symm.trans pair.right)

theorem balanced (p : Rat) : (p + (1 - p))/2 = 1/2 := by grind

def edge (prior current : Bool) := prior && !current

def wire (swap : Bool) (x y : Bool) : Bool := if swap then y else x

theorem oneEdge (n s : Nat) (hs : 0 < s) :
    edge (decide (n-1 < s)) (decide (n < s)) = true ↔ n = s := by
  simp [edge]
  omega

theorem exchange (swap x y : Bool) :
    wire swap (wire swap x y) (wire swap y x) = x := by
  cases swap <;> rfl

theorem spare (swap x : Bool) : wire swap x x = x := by
  cases swap <;> rfl

theorem phase (p : Nat) :
    p+3+2 = p+5 ∧ p+5+4 = p+9 ∧ p+9+20 = p+7+22 ∧
    p+9+1+14 = p+24 ∧ p+9+20 = p+24+5 := by omega

open Paula.Mirror

theorem split_after_first :
    9/16 ≤ trust (trust (1/2) 1) 1 ∧ trust (trust (1/2) 1) 0 < 9/16 ∧
    trust (repeatReport 2 (1/2) 1) 0 < 9/16 ∧
    9/16 ≤ trust (repeatReport 3 (1/2) 1) 0 := by decide +kernel

theorem threshold (v : Rat) :
    9/16 ≤ trust v 0 ↔ 36/49 ≤ v := by
  unfold trust Paula.Revisit.update
  grind

theorem single_receipt_difference (p : Rat) :
    trust p 1 - trust p 0 = 15/64 := by
  unfold trust Paula.Revisit.update
  grind

theorem earliest_read (q k : Nat) (hq : 9 ≤ q ∧ q ≤ 32) (hk : 9 ≤ k ∧ k ≤ 32) :
    q + 308 > 168 + 4*24 + k := by omega

theorem window (p : Rat) :
    (9/16 ≤ trust p 1 ∧ trust p 0 < 9/16) ↔
      (3/7 ≤ p ∧ p < 36/49) := by
  unfold trust Paula.Revisit.update
  grind

theorem both (p q : Rat) :
    (9/16 ≤ trust p 1 ∧ 9/16 ≤ trust q 1 ∧
     trust p 0 < 9/16 ∧ trust q 0 < 9/16) ↔
      ((3/7 ≤ p ∧ p < 36/49) ∧ (3/7 ≤ q ∧ q < 36/49)) := by
  rw [← window, ← window]
  grind

end Paula.Counterfactual
