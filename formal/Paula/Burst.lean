import Paula.Crosstalk

/-! The rate trace as a sum over spike ages. The most recent event
    appears first in the Boolean history and has age one. Input firing,
    clock and absence of other rate modulation are assumptions. -/
namespace Paula.Burst

open Paula Paula.Doublet Paula.Consistency Paula.Peak

def rate : List Bool → Rat
  | [] => 0
  | b :: bs => 7/8 * rate bs + if b then 1/8 else 0

def ages : List Bool → List Nat
  | [] => []
  | b :: bs =>
    let later := (ages bs).map (fun h => h+1)
    if b then 1 :: later else later

def sum (xs : List Nat) : Rat :=
  (xs.map (fun h => (7/8 : Rat)^(h-1)/8)).sum

theorem shift (xs : List Nat) (hp : ∀ a ∈ xs, 1 ≤ a) :
    sum (xs.map (fun i => i+1)) = 7/8 * sum xs := by
  induction xs with
  | nil => simp [sum]
  | cons h hs ih =>
    have he : 1 ≤ h := hp h (by simp)
    have hi := ih (by grind)
    unfold sum at hi ⊢
    cases h with
    | zero => omega
    | succ n =>
      simp only [List.map_cons, List.sum_cons, Nat.succ_sub_one, Rat.pow_succ]
      grind

theorem positive (bs : List Bool) : ∀ a ∈ ages bs, 1 ≤ a := by
  cases bs with
  | nil => simp [ages]
  | cons b bs => cases b <;> simp [ages] <;> grind

theorem expansion (bs : List Bool) : rate bs = sum (ages bs) := by
  induction bs with
  | nil => simp [rate, ages, sum]
  | cons b bs ih =>
    have h := shift _ (positive bs)
    rw [rate, ih, ← h, ages]
    cases b <;> simp [sum] <;> grind

def early := [32,31,30,29,9]
def lateBurst := [32,12,11,10,9]
def durationFor (b : Rat) (xs : List Nat) := b - (b-2) * sum xs

set_option maxRecDepth 4096 in
theorem signs :
    durationFor 9 early < 9 ∧ durationFor 9 lateBurst < 9 ∧
    9 < durationFor 10 early ∧ durationFor 10 lateBurst < 9 ∧
    9 < durationFor 11 early ∧ 9 < durationFor 11 lateBurst := by
  decide +kernel

def off (P : NeuronParams) (w : Rat) :=
  atEcho P (9/16) (1/2 - 1/16777216) false 9 w

theorem learning (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (he : P.eta_post = 1/1048576) (w : Rat) :
    off P w = 1/2 + (if 9 ≤ w then 8 else -10)/16777216 := by
  have ho : nmFactor 1 (9/16) 1 = 9/16 := by unfold nmFactor ratMax; grind
  unfold off atEcho
  simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, hz, he, ho, Bool.false_eq_true,
             ↓reduceIte, ite_eq_left (show (1:Rat) > 0 by decide)]
  split <;> rw [clamp_of_mem] <;> grind

theorem paired (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (he : P.eta_post = 1/1048576) :
    1/2 < off P (durationFor 10 early) ∧ off P (durationFor 10 lateBurst) < 1/2 := by
  have hs := signs.2.2
  rw [learning P h hz he, learning P h hz he]
  grind

end Paula.Burst
