import Paula.Prospective

/-!
A read-dependent threshold crossing. The sign of the OFF update changes
if the last spike is within the learning window. No change to synaptic
parameters is made. These theorems do not prove the surrounding schedule.
-/
namespace Paula.Peak

open Paula Paula.Consistency Paula.Doublet Paula.Evidence

/-- For 34 inputs and c=1, immediately after a spike the exponential rate
    is in [1/8,1]. Each of the following silent ticks multiplies it by 7/8. -/
def decayed (g : Nat) : Rat := (7/8 : Rat)^(g-1)

def duration (f : Rat) : Rat := 34 - 32*f

set_option maxRecDepth 16384 in
set_option maxHeartbeats 4000000 in
theorem endpoints :
    ∀ i : Fin 40, let g := i.val + 2
      0 < decayed g ∧ decayed g ≤ 1 ∧
      (g < 34 → (g : Rat) ≤ duration (decayed g)) ∧
      (34 ≤ g → duration (1/8 * decayed g) < (g : Rat)) := by
  decide +kernel

/-- If the final duplicate read fired, the echo two to 41 ticks later
    is within the learning window exactly up to and including gap 33. -/
theorem boundary (g : Nat) (hg : 2 ≤ g ∧ g ≤ 41) (r : Rat) (hr : 1/8 ≤ r ∧ r ≤ 1) :
    (g : Rat) ≤ duration (r * decayed g) ↔ g < 34 := by
  have H := endpoints ⟨g-2, by omega⟩
  change let k := g - 2 + 2
         0 < decayed k ∧ decayed k ≤ 1 ∧
         (k < 34 → (k : Rat) ≤ duration (decayed k)) ∧
         (34 ≤ k → duration (1/8 * decayed k) < (k : Rat)) at H
  rw [Nat.sub_add_cancel hg.1] at H
  dsimp only at H
  have hn : 0 ≤ decayed g := by grind
  have hl := Rat.mul_nonneg (show 0 ≤ r - 1/8 by grind) hn
  have hu := Rat.mul_nonneg (show 0 ≤ 1 - r by grind) hn
  unfold duration at *
  grind

/-- An OFF instructor cannot force a false positive during the bounded
    schedule, even if the teaching contact itself accumulates efficacy.
    The two bounds on drift are hypotheses on each execution. -/
theorem off_bound (w u : Rat)
    (hw : w ≤ 1/2 + (1/2 + 524287 * (15/16)) / 1048576)
    (hu : u ≤ 524287 * (15/16) / 1048576) :
    w + (u-1) < 1/2 := by grind

/-- One step of sign selection for a late read. If an ON event occurs
    it elicits a spike regardless of the earlier read. -/
def late (P : NeuronParams) (q w : Rat) (on : Bool) : Rat :=
  if 1/2 ≤ w then
    stepPlasticityWeight P (nmFactor 1 (if on then 1-q else q) 1) 1 1 0 w
  else instruct P q w on

/-- The actual local plasticity operator with learning direction inferred
    from the last firing age. The caller supplies the clock and contact
    currents establishing the spike history hypotheses below. -/
def atEcho (P : NeuronParams) (q w : Rat) (on : Bool) (age win : Rat) : Rat :=
  stepPlasticityWeight P (nmFactor 1 (if on then 1-q else q) 1)
    (if age ≤ win then 1 else -1) 1 0 w

theorem selection (P : NeuronParams) (q w age win r : Rat) (on : Bool)
    (g : Nat) (hg : 2 ≤ g ∧ g ≤ 41) (hr : 1/8 ≤ r ∧ r ≤ 1)
    (ho : on = true → age = 0) (hw : 2 ≤ win ∧ win ≤ 34)
    (hs : on = false → 1/2 ≤ w → age = (g : Rat) ∧ win = duration (r * decayed g))
    (he : on = false → ¬1/2 ≤ w → 34 < age) :
    atEcho P q w on age win =
      if g < 34 then late P q w on else instruct P q w on := by
  have hb := boundary g hg r hr
  unfold atEcho late instruct
  cases on <;> grind

theorem absorbing (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (q w : Rat) (hq : 0 ≤ q ∧ q ≤ 1) (hw : 1/2 ≤ w) (y : Bool) :
    1/2 ≤ late P q w y := by
  have hi : nmFactor 1 (1-q) 1 = 1-q := by unfold nmFactor ratMax; grind
  have ho : nmFactor 1 q 1 = q := by unfold nmFactor ratMax; grind
  have hp := Rat.mul_nonneg h.rate.1 hq.1
  have hm := Rat.mul_nonneg h.rate.1 (show 0 ≤ 1-q by grind)
  cases y <;> simp only [late, ite_eq_left hw, stepPlasticityWeight, h.mode, h.lo, h.hi, hz,
      hi, ho, Bool.false_eq_true, ↓reduceIte, ite_eq_left (show (1:Rat) > 0 by decide)] <;>
    unfold clamp <;> grind

/-- The input list is the subsequence for this one contact, newest first.
    `normal` and `held` differ only in their choice of sign. -/
def normal (P : NeuronParams) (q w : Rat) : List Bool → Rat
  | [] => w
  | y :: ys => instruct P q (normal P q w ys) y

def held (P : NeuronParams) (q w : Rat) : List Bool → Rat
  | [] => w
  | y :: ys => late P q (held P q w ys) y

def ever (P : NeuronParams) (q w : Rat) : List Bool → Prop
  | [] => 1/2 ≤ w
  | y :: ys => 1/2 ≤ normal P q w (y :: ys) ∨ ever P q w ys

/-- Each emitted bit is the running maximum of the corresponding normal
    bit over this context, including its prior. Before its first crossing
    the two contact weights coincide exactly. -/
theorem maximum (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (q w : Rat) (hq : 0 ≤ q ∧ q ≤ 1) (ys : List Bool) :
    (1/2 ≤ held P q w ys ↔ ever P q w ys) ∧
    (¬ever P q w ys → held P q w ys = normal P q w ys) := by
  induction ys with
  | nil => simp [held, ever, normal]
  | cons y ys ih =>
    rw [ever, held, normal]
    by_cases hprior : ever P q w ys
    · have he := absorbing P h hz q _ hq (ih.1.mpr hprior) y
      grind
    · have hn : ¬(1/2 ≤ held P q w ys) := by grind
      rw [late, ite_eq_right hn, ih.2 hprior]
      grind

/-- The safe trajectory is the conditional-frequency comparison as long
    as the finite horizon excludes clipping. Counts here belong to the
    active context only, including all earlier exposures. -/
def pos : List Bool → Rat
  | [] => 0
  | y :: ys => pos ys + if y then 1 else 0

theorem counts (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (q : Rat) (hq : 0 ≤ q ∧ q ≤ 1) (ys : List Bool)
    (hc : P.eta_post * ((ys.length : Rat) + 1) ≤ 1/2) :
    normal P q (code P.eta_post q 0 0) ys =
      code P.eta_post q (pos ys) ys.length := by
  have hp : ∀ xs : List Bool, 0 ≤ pos xs ∧ pos xs ≤ (xs.length : Rat) := by
    intro xs
    induction xs with
    | nil => simp [pos]
    | cons y xs ih => cases y <;> simp [pos] <;> grind
  induction ys with
  | nil => simp [normal, pos]
  | cons y ys ih =>
    have hr := h.rate.1
    simp only [List.length_cons, Rat.natCast_add, show ((1 : Nat) : Rat) = 1 by rfl] at hc ⊢
    rw [normal, ih (by grind), pos]
    apply update P h hz _ _ _ hq y
    have h0 := hp ys
    apply bound hr hq _ hc
    cases y <;> grind

end Paula.Peak
