import Paula.Peak

/-!
A fixed collateral can alter the sign of the lesson given to another active
contact. Times, releases and a silent OFF are execution hypotheses. `recent`
means the donor actually spiked inside the PAULA window, not that it simply
received an extra input. The caller checks that the count code starts at
its prior and only instructed echoes change its weight.
-/
namespace Paula.Crosstalk

open Paula Paula.Consistency Paula.Doublet Paula.Peak

def value (eta q n k c : Rat) := 1/2 + eta * (k + 1/2 - q*(n+1-2*c))

structure Event where
  on : Bool
  recent : Bool

def inc (e : Event) : Rat := if e.on then 1 else 0
def fault (e : Event) : Rat := if e.on then 0 else if e.recent then 1 else 0

def learn (P : NeuronParams) (q w : Rat) (e : Event) : Rat :=
  stepPlasticityWeight P (nmFactor 1 (if e.on then 1-q else q) 1)
    (if e.on || e.recent then 1 else -1) 1 0 w

theorem selection (P : NeuronParams) (q w age win r : Rat) (on spiked : Bool)
    (g : Nat) (hg : 2 ≤ g ∧ g ≤ 41) (hr : 1/8 ≤ r ∧ r ≤ 1)
    (ho : on = true → age = 0) (hw : 2 ≤ win ∧ win ≤ 34)
    (hs : on = false → spiked = true → age = (g : Rat) ∧ win = duration (r * decayed g))
    (he : on = false → spiked = false → 34 < age) :
    atEcho P q w on age win = learn P q w ⟨on, spiked && decide (g < 34)⟩ := by
  have hb := boundary g hg r hr
  unfold atEcho learn
  cases on <;> cases spiked <;> simp <;> grind

theorem bound {eta q n k c : Rat} (he : 0 ≤ eta) (hq : 0 ≤ q ∧ q ≤ 1)
    (hk : 0 ≤ k ∧ 0 ≤ c ∧ k+c ≤ n) (hc : eta * (n+1) ≤ 1/2) :
    0 ≤ value eta q n k c ∧ value eta q n k c ≤ 1 := by
  have h0 := Rat.mul_nonneg hq.1 (show 0 ≤ n+1 by grind)
  have h1 := Rat.mul_nonneg (show 0 ≤ 1-q by grind) (show 0 ≤ n+1 by grind)
  have h2 := Rat.mul_nonneg hq.1 hk.2.1
  have h3 := Rat.mul_nonneg hq.1 (show 0 ≤ n-k-c by grind)
  have h4 := Rat.mul_nonneg (show 0 ≤ 1-q by grind) hk.2.1
  have hmul := Rat.mul_nonneg hq.1 hk.1
  have h5 := Rat.mul_nonneg he (show 0 ≤ (n+1) - (k + 1/2 - q*(n+1-2*c)) by grind)
  have h6 := Rat.mul_nonneg he (show 0 ≤ (n+1) + (k + 1/2 - q*(n+1-2*c)) by grind)
  unfold value
  grind

theorem update (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (q n k c : Rat) (hq : 0 ≤ q ∧ q ≤ 1) (e : Event)
    (hb : let w := value P.eta_post q (n+1) (k+inc e) (c+fault e)
          0 ≤ w ∧ w ≤ 1) :
    learn P q (value P.eta_post q n k c) e =
      value P.eta_post q (n+1) (k+inc e) (c+fault e) := by
  have hi : nmFactor 1 (1-q) 1 = 1-q := by unfold nmFactor ratMax; grind
  have ho : nmFactor 1 q 1 = q := by unfold nmFactor ratMax; grind
  rcases e with ⟨y, r⟩
  cases y <;> cases r <;>
    simp only [learn, inc, fault, stepPlasticityWeight, h.mode, h.lo, h.hi, hz, hi, ho,
      Bool.or_true, Bool.or_false, Bool.false_eq_true, ↓reduceIte,
      ite_eq_left (show (1:Rat) > 0 by decide)] at * <;>
    rw [clamp_of_mem] <;> unfold value at * <;> grind

-- The active contact's own event list, newest first.
def history (P : NeuronParams) (q : Rat) : List Event → Rat
  | [] => value P.eta_post q 0 0 0
  | e :: es => learn P q (history P q es) e

def tally (f : Event → Rat) : List Event → Rat
  | [] => 0
  | e :: es => tally f es + f e

theorem valid (es : List Event) :
    0 ≤ tally inc es ∧ 0 ≤ tally fault es ∧ tally inc es + tally fault es ≤ (es.length : Rat) := by
  induction es with
  | nil => simp [tally] <;> grind
  | cons e es ih =>
    rcases e with ⟨y,r⟩
    cases y <;> cases r <;> simp [tally, inc, fault] <;> grind

theorem counts (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (q : Rat) (hq : 0 ≤ q ∧ q ≤ 1) (es : List Event)
    (hc : P.eta_post * ((es.length : Rat) + 1) ≤ 1/2) :
    history P q es = value P.eta_post q es.length (tally inc es) (tally fault es) := by
  induction es with
  | nil => simp [history, tally]
  | cons e es ih =>
    have hr := h.rate.1
    have hv := valid (e :: es)
    simp only [tally, List.length_cons, Rat.natCast_add, show ((1 : Nat) : Rat) = 1 by rfl] at hc hv ⊢
    rw [history, ih (by grind)]
    exact update P h hz _ _ _ _ hq e (bound hr hq hv hc)

-- Lower thresholds can have more contaminated OFF events. They cannot
-- fall below threshold while the higher one is active. This is an
-- implication on bits, not a nonincreasing weight invariant.
theorem ordered {eta lo hi n k a b : Rat} (he : 0 ≤ eta) (hk : 0 ≤ k)
    (hq : 0 ≤ lo ∧ lo ≤ hi) (hc : b ≤ a)
    (hh : 1/2 ≤ value eta hi n k b) : 1/2 ≤ value eta lo n k a := by
  unfold value at *
  have hp := Rat.mul_nonneg hq.1 (show 0 ≤ a-b by grind)
  by_cases hx : 0 ≤ n+1-2*b
  · have h := Rat.mul_nonneg (show 0 ≤ hi-lo by grind) hx
    have hd := Rat.mul_nonneg he (show 0 ≤ hi*(n+1-2*b) - lo*(n+1-2*a) by grind)
    grind
  · have h := Rat.mul_nonneg hq.1 (show 0 ≤ 2*a-(n+1) by grind)
    have hd := Rat.mul_nonneg he (show 0 ≤ k + 1/2 - lo*(n+1-2*a) by grind)
    grind

/-- A history shared by all thresholds. For one sensory channel this
    gives the addressed relay, its extra input's relay, the presence of
    an unblocked near collateral and the next sensory bit. -/
structure Trial where
  target : Nat
  donor : Nat
  near : Bool
  on : Bool

def fires (eta q : Rat) (es : List Event) : Bool :=
  decide (1/2 ≤ value eta q es.length (tally inc es) (tally fault es))

def events (eta q : Rat) : List Trial → Nat → List Event
  | [], _ => []
  | t :: ts, i =>
    let previous := events eta q ts i
    if i = t.target then
      ⟨t.on, t.near && fires eta q (events eta q ts t.donor)⟩ :: previous
    else previous

def agrees (es fs : List Event) : Prop :=
  es.length = fs.length ∧ tally inc es = tally inc fs ∧ tally fault fs ≤ tally fault es

theorem bits {eta lo hi : Rat} (he : 0 ≤ eta) (hq : 0 ≤ lo ∧ lo ≤ hi)
    {es fs : List Event} (ha : agrees es fs)
    (h : fires eta hi fs = true) : fires eta lo es = true := by
  have hk := (valid es).1
  simp only [fires, decide_eq_true_eq] at h ⊢
  rw [← ha.1, ← ha.2.1] at h
  exact ordered he hk hq ha.2.2 h

theorem network {eta lo hi : Rat} (he : 0 ≤ eta) (hq : 0 ≤ lo ∧ lo ≤ hi)
    (ts : List Trial) (i : Nat) :
    agrees (events eta lo ts i) (events eta hi ts i) := by
  induction ts generalizing i with
  | nil => simp [events, agrees]
  | cons t ts ih =>
    have hd := bits he hq (ih t.donor)
    have hu := ih i
    rw [events, events]
    by_cases ht : i = t.target
    · simp only [ht, ↓reduceIte, agrees, List.length_cons, tally, inc, fault] at hu ⊢
      split <;> grind
    · simp only [ht, ↓reduceIte]
      exact hu

theorem population {eta lo hi : Rat} (he : 0 ≤ eta) (hq : 0 ≤ lo ∧ lo ≤ hi)
    (ts : List Trial) (i : Nat)
    (up : fires eta hi (events eta hi ts i) = true) :
    fires eta lo (events eta lo ts i) = true :=
  bits he hq (network he hq ts i) up

end Paula.Crosstalk
