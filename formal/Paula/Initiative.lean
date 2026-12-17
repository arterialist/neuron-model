import Paula.Prospective

/-! Conditional electrical obligations for a five-way active-pause circuit.
No claim about physical movement or causal identification from observation. -/
namespace Paula.Initiative
open Paula Paula.Evidence Paula.Doublet

theorem onset (i : Nat) (h : i < 24) :
    7+i+1+1 = 9+i ∧ 9+i+1+(24-i) = 34 ∧
    136 ≤ 168-(9+i) ∧ 168-(9+i) ≤ 159 ∧
    135 ≤ 167-(9+i) ∧ 167-(9+i) ≤ 158 := by omega

theorem pairing (q : Nat) :
    q+1+34 = q+34+1 ∧ q+35+60+60+14+1 = q+7*24+2 ∧
    q+35+13+13+12+1 = q+3*24+2 ∧ q+35+60+60+62+1 = q+9*24+2 ∧
    q+24+2-(q+3) = 23 := by omega

theorem accept (own ready : Bool) (other veto : Nat) :
    3 ≤ (if own then 2 else 0) + (if ready then 2 else 0) -
           (2*other + 4*veto : Nat) ↔
      own = true ∧ ready = true ∧ other = 0 ∧ veto = 0 := by
  cases own <;> cases ready <;> simp <;> omega

theorem admission (s : Rat) (h : s ≤ (255/256 : Rat)^2*(9/32)) :
    1/2+s < 7/8 := by grind

def fatigue (s : Rat) (spike : Bool) : Rat :=
  255/256*s + (if spike then 1/256 else 0)

def train (s : Rat) (n : Nat) : Rat := 1 - (1-s)*(255/256 : Rat)^n

theorem episode (s : Rat) (n : Nat) :
    train s 0 = s ∧ fatigue (train s n) true = train s (n+1) := by
  simp only [fatigue, train, Rat.pow_succ, Rat.pow_zero, ↓reduceIte]
  grind

theorem recover (s : Rat) (n : Nat) :
    fatigue (s*(255/256 : Rat)^n) false = s*(255/256 : Rat)^(n+1) := by
  simp only [fatigue, Rat.pow_succ, Bool.false_eq_true, ↓reduceIte]
  grind

theorem sustained (s : Rat) : 1/2+s ≤ 17/16 ↔ s ≤ 9/16 := by grind

theorem monotone (s : Rat) (hs : 0 ≤ s ∧ s ≤ 1) :
    s ≤ fatigue s true ∧ fatigue s true ≤ 1 ∧ 0 ≤ fatigue s false ∧ fatigue s false ≤ s := by
  unfold fatigue
  grind

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem limits :
    train ((255/256 : Rat)^2*(9/32)) 127 ≤ 9/16 ∧
    9/16 < train ((255/256 : Rat)^2*(9/32)) 128 ∧
    train 0 211 ≤ 9/16 ∧ 9/16 < train 0 212 ∧
    (255/256 : Rat)^178 < 1/2 ∧ 1/2 < (255/256 : Rat)^177 := by
  decide +kernel

theorem ordered_start (a b : Rat) (ha : a ≤ b) (n : Nat)
    (hn : 0 ≤ (255/256 : Rat)^n) : train a n ≤ train b n := by
  have := Rat.mul_nonneg (show 0 ≤ b-a by grind) hn
  unfold train
  grind

theorem holdoff (q gamma : Rat) (hq : 9/16 < q) (hg : 1/2 < gamma) :
    9/32 < q * gamma := by
  have := Rat.mul_pos (show 0 < q - 9/16 by grind) (show 0 < gamma-1/2 by grind)
  grind

theorem payment (P : NeuronParams) (hp : UnitHebb P) (hz : P.rh_decay = 0)
    (he : P.eta_post = 1/8) (q w : Rat) (hq : 0 ≤ q ∧ q ≤ 1) (y : Bool) :
    instruct P q w y = clamp (w + (1/8)*((if y then 1 else 0)-q)) 0 1 := by
  rw [Prospective.selected P hp hz q w hq y, he]

theorem dial (active pause j : Nat) :
    2*j+1 ≤ 2*active-2*pause ↔ j < active-pause := by omega

theorem cancel (left right pause : Int) : left-pause-(right-pause) = left-right := by omega

theorem reverses (p : Bool) :
    let a := if p then (7 : Nat) else 1
    let b := if p then (1 : Nat) else 7
    ((7-a)+(1-b) ≥ 6 ↔ p = false) ∧
    ((1-a)+(7-b) ≥ 6 ↔ p = true) := by cases p <;> decide

theorem proposal :
    77+2*29 < 160 ∧ 106+29 < 160 ∧ 160 ≤ 106+2*29 ∧
    132 < 160 ∧ 160 ≤ 132+29 := by decide

end Paula.Initiative
