import Paula.Prospective

/-! A positive-only gate for remembered conjunctions.

  A history consists of releases of a single unit input, newest first.
  'none' denotes release together with one activating instructor, 'some d'
  denotes a release alone with arbitrary learning direction d. Other
  events do not release at this port and have zero effect there. This
  local result assumes that the wiring actually implements this schedule.
-/
namespace Paula.Association
open Paula Paula.Doublet

def strength (P : NeuronParams) : List (Option Rat) → Rat
  | [] => 0
  | none :: xs => stepPlasticityWeight P (nmFactor 1 1 1) 1 1 0 (strength P xs)
  | some d :: xs => stepPlasticityWeight P (nmFactor 1 0 1) d 1 0 (strength P xs)

theorem mark (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (he : P.eta_post = 1/2) (w : Rat) :
    stepPlasticityWeight P (nmFactor 1 1 1) 1 1 0 w = clamp (w + 1/2) 0 1 := by
  have hm : nmFactor 1 1 1 = 1 := by unfold nmFactor ratMax; grind
  simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, he, hz, hm,
    ite_eq_left (show (1:Rat) > 0 by decide)]
  grind

theorem membership (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (he : P.eta_post = 1/2) (xs : List (Option Rat)) :
    (0 ≤ strength P xs ∧ strength P xs ≤ 1) ∧
    (1/2 ≤ strength P xs ↔ none ∈ xs) := by
  induction xs with
  | nil => simp [strength]; grind
  | cons event xs ih =>
    cases event with
    | none =>
      rw [strength, mark P h hz he]
      simp only [List.mem_cons]
      unfold clamp
      grind
    | some d =>
      rw [strength, Prospective.protected_read P h hz d _ ih.1]
      simpa using ih

/-- The instructor's own port stays at the upper bound, with or without a cue. -/
theorem fixed (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (he : P.eta_post = 1/2) (k : Rat) (hk : k = 0 ∨ k = 1) :
    stepPlasticityWeight P (nmFactor 1 1 k) 1 1 0 1 = 1 := by
  rcases hk with rfl | rfl
  · have hm : nmFactor 1 1 0 = 2 := by unfold nmFactor ratMax; grind
    simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, he, hz, hm,
      ite_eq_left (show (1:Rat) > 0 by decide)]
    unfold clamp
    grind
  · rw [mark P h hz he]
    unfold clamp
    grind

/-- Two simultaneous context releases prevent registration, even with a teacher. -/
theorem collision (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (w : Rat) (hw : 0 ≤ w ∧ w ≤ 1) :
    stepPlasticityWeight P (nmFactor 1 1 2) 1 1 0 w = w := by
  have hm : nmFactor 1 1 2 = nmFactor 1 0 1 := by unfold nmFactor ratMax; grind
  rw [hm, Prospective.protected_read P h hz _ _ hw]

end Paula.Association
