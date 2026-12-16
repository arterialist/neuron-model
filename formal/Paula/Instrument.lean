import Paula.Prospective

/-!
Local proof obligations for the three-relation instrument experiment.
All claims are conditional on actual arrivals and the graph. The mechanical
response, exact spike schedules and delivered port values need separate tests.
-/
namespace Paula.Instrument
open Paula Paula.Doublet Paula.Evidence

theorem arrival (k : Nat) :
    (60+60+37) + k*(60+60+60) = 180*k + 157 ∧
    180*k+179+60+60+39 = 180*(k+1)+158 ∧
    180*k+162+60+60+58 = 180*(k+1)+160 ∧
    180*(k+1)+160 - (180*k+163) = 177 := by
  omega

theorem occupied (hits : Nat) (h : hits ≤ 10) (pulse : Bool) :
    29 ≤ 2*hits + (if pulse then 20 else 0) ↔ pulse = true ∧ 5 ≤ hits := by
  cases pulse <;> simp <;> omega

theorem comparison (w : Rat) (hw : 0 ≤ w ∧ w ≤ 1) (cue on : Bool) :
    1/2 ≤ (if cue then w else 0) + (if on then (1 : Rat) else -1) ↔ on = true := by
  cases on <;> cases cue <;> simp <;> grind

def step (w : Rat) (y : Bool) :=
  clamp (w + if y then 1/4 else -1/4) 0 1

theorem from_learning (p : NeuronParams) (h : UnitHebb p) (hz : p.rh_decay = 0)
    (he : p.eta_post = 1/2) (w : Rat) (on : Bool) :
    instruct p (1/2) w on = step w on := by
  rw [Prospective.selected p h hz _ _ (by grind), he]
  cases on <;> unfold step <;> grind

theorem overwrite (w : Rat) (hw : 0 ≤ w ∧ w ≤ 1) (y : Bool) :
    1/2 ≤ step (step (step w y) y) y ↔ y = true := by
  cases y <;> unfold step clamp <;> grind

theorem two_can_overlap :
    1/2 ≤ step (step 1 false) false ∧ 1/2 ≤ step (step 0 true) true := by
  unfold step clamp
  grind

theorem one_from_birth (y : Bool) :
    1/2 ≤ step (1/4) y ↔ y = true := by cases y <;> unfold step clamp <;> grind

/-- Effects are reached via the actual sequence of activated relations.
    A fixed anatomy can implement this operation even for a nonfunctional map. -/
def reaches {A P K D : Type} (b : A → P → Prop) (c : P → K → Prop)
    (f : K → D → Prop) (a : A) (d : D) :=
  ∃ p, b a p ∧ ∃ k, c p k ∧ f k d

theorem exact_path {A P K D : Type} (b : A → P) (c : P → K) (f : K → D)
    (a : A) (d : D) :
    reaches (fun x y => b x = y) (fun x y => c x = y) (fun x y => f x = y) a d
      ↔ f (c (b a)) = d := by
  unfold reaches
  simp

theorem unique {A D : Type} (f : A → D) (inj : ∀ x y, f x = f y → x = y)
    (d : D) (x y : A) (hx : f x = d) (hy : f y = d) : x = y := by
  exact inj x y (hx.trans hy.symm)

theorem pursuit (explore other : Nat) (ho : other < 32) :
    other < explore + 32 := by omega

theorem persistence (explore other : Nat) (ho : other < 16) :
    other < explore + 18 := by omega

/-- A fixed unambiguous strike under all 24 pointer permutations. Use units
    of a third. For a silent or nonunique strike every summand is zero. -/
theorem balanced (n : Int) : 3*n - (n+n+n) = 0 := by omega

end Paula.Instrument
