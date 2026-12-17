import Paula.Prospective

/-!
Local algebra conditional on the static code, timing and arrival assumptions.
The histories are sums of actual signed outcomes, not state in a host learner.
No spherical or constant-cardinality assumption licenses a nonbinary release.
-/
namespace Paula.Overlap
open Paula Paula.Evidence Paula.Doublet

theorem timing (h : Nat) (hh : 0 < h) (fan : Nat) (hf : fan ≤ 18) :
    2 + 24*(h-1) + 23 + 1 + 1 = 24*h+3 ∧
    2+1+1+1 = (5 : Nat) ∧
    fan < 24+3-5 ∧ fan < 24+3-7 ∧ 24+3-(2+21+1+1) = (2 : Nat) := by
  omega

theorem teacher (r x : Rat) (hr : 0 < r) (hx : 0 ≤ x ∧ x ≤ r) (y : Bool) :
    r/2 ≤ x + (if y then r else -r) ↔ y = true := by
  cases y <;> simp <;> grind

theorem modulation (q : Rat) (hq : 0 ≤ q ∧ q ≤ 1) :
    nmFactor 1 q (1/2+1/2) = q ∧ nmFactor 1 q (1/4+1/4+1/4+1/4) = q ∧
    nmFactor 1 q 2 = 0 ∧ nmFactor 1 q 4 = 0 := by
  unfold nmFactor ratMax
  grind

/-- With operator gain g, correct direction forces both teaching contacts
    to remain at their bounds. This covers teaching before the first echo. -/
theorem endpoints (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (g : Rat) (hg : 0 ≤ g) :
    stepPlasticityWeight P g 1 1 0 1 = 1 ∧
    stepPlasticityWeight P g (-1) 1 0 0 = 0 := by
  have := Rat.mul_nonneg h.rate.1 hg
  simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, hz,
      ite_eq_left (show (1:Rat) > 0 by decide)]
  unfold clamp
  grind

theorem interior (k n q : Rat) (hk : 0 ≤ k ∧ k ≤ n)
    (hn : n ≤ 65536) (hq : 0 ≤ q ∧ q ≤ 1) :
    1/5 < code (1/262144) q k n ∧ code (1/262144) q k n < 4/5 := by
  have := Rat.mul_nonneg hq.1 (show 0 ≤ n+1 by grind)
  have := Rat.mul_nonneg (show 0 ≤ 1-q by grind) (show 0 ≤ n+1 by grind)
  unfold code
  grind

/-- Sum over any finite list of coactive evidence contacts. k and n here
    include duplicate contributions when a sample is on both active ports. -/
def current (e q : Rat) : List (Rat × Rat) → Rat
  | [] => 0
  | (k,n)::l => code e q k n + current e q l

def mass : List (Rat × Rat) → Rat
  | [] => 0
  | _::l => 1 + mass l

def hits : List (Rat × Rat) → Rat
  | [] => 0
  | (k,_)::l => k + hits l

def visits : List (Rat × Rat) → Rat
  | [] => 0
  | (_,n)::l => n + visits l

theorem aggregate (e q : Rat) (l : List (Rat × Rat)) :
    current e q l = mass l/2 + e*(mass l/2 + hits l - q*(mass l + visits l)) := by
  induction l with
  | nil => simp [current, mass, hits, visits] <;> grind
  | cons a l ih =>
    obtain ⟨k,n⟩ := a
    simp only [current, mass, hits, visits, ih, code]
    grind

theorem readout (e q : Rat) (he : 0 < e) (l : List (Rat × Rat)) :
    mass l/2 ≤ current e q l ↔ q*(mass l + visits l) ≤ mass l/2 + hits l := by
  rw [aggregate]
  constructor
  · intro h
    by_cases hn : q*(mass l + visits l) ≤ mass l/2 + hits l
    · exact hn
    have := Rat.mul_pos he (show 0 < q*(mass l + visits l) - (mass l/2 + hits l) by grind)
    grind
  · intro h
    have := Rat.mul_nonneg (show 0 ≤ e by grind)
      (show 0 ≤ mass l/2 + hits l - q*(mass l + visits l) by grind)
    grind

/-- x is dose times overlap, D is the positive pre-treatment exposure
    including the prior. The contrast cancels the initial positive mass a. -/
def response (a D x : Rat) := (a+x)/(D+x) - a/(D+x)

def odds (c : Rat) := c/(1-c)

theorem contrast (a D x : Rat) : response a D x = x/(D+x) := by
  simp only [response, Rat.div_def]
  grind

theorem linear (a D x : Rat) (hd : 0 < D) (hx : 0 ≤ x) :
    odds (response a D x) = x/D := by
  rw [contrast]
  have he := Rat.div_mul_cancel (a := x) (show D+x ≠ 0 by grind)
  have h : 1-x/(D+x) ≠ 0 := by grind
  have ho := Rat.div_mul_cancel (a := x/(D+x)) h
  have hk := Rat.div_mul_cancel (a := x) (show D ≠ 0 by grind)
  have hm := Rat.mul_inv_cancel D (show D ≠ 0 by grind)
  unfold odds
  grind

theorem self_probe (a D m k : Rat) (hd : 0 < D) (hm : 0 ≤ m) (hk : 0 ≤ k) :
    odds (response a D (m*k)) = k * odds (response a D m) := by
  rw [linear _ _ _ hd (Rat.mul_nonneg hm hk), linear _ _ _ hd hm]
  simp only [Rat.div_def]
  grind

/-- With one dose factor per source and one exposure factor per target,
    even zeros are allowed. The three symmetric overlaps can differ. -/
theorem cycle (ab bc ca a b c da db dc : Rat) :
    (a*ab/db)*(b*bc/dc)*(c*ca/da) = (b*ab/da)*(c*bc/db)*(a*ca/dc) := by
  simp only [Rat.div_def]
  grind

def share : List (Bool × Bool × Bool) → (Rat × Rat × Rat × Rat)
  | [] => (0,0,0,0)
  | (a,b,c)::l =>
    let (ab,bc,ac,n) := share l
    (ab + (if a && b then 1 else 0), bc + (if b && c then 1 else 0),
     ac + (if a && c then 1 else 0), n + (if b then 1 else 0))

/-- Inclusion-exclusion on the contacts active for the middle cue.
    For equal positive code sizes, division by n gives the triangle test. -/
theorem triangle (l : List (Bool × Bool × Bool)) :
    let (ab,bc,ac,n) := share l
    ab + bc ≤ n + ac := by
  induction l with
  | nil => simp [share]
  | cons triple l ih =>
    obtain ⟨a,b,c⟩ := triple
    obtain ⟨ab,bc,ac,n,h⟩ : ∃ i j k n, share l = (i,j,k,n) :=
      ⟨_,_,_,_,rfl⟩
    rw [h] at ih
    rw [share, h]
    cases a <;> cases b <;> cases c <;> simp_all <;> grind

theorem contrast_band (p q u v e : Rat) (hp : -e ≤ u-p ∧ u-p ≤ e)
    (hq : -e ≤ v-q ∧ v-q ≤ e) :
    -2*e ≤ (u-v)-(p-q) ∧ (u-v)-(p-q) ≤ 2*e := by grind

/-- A population of midpoint comparisons with count c gives the
    half-bin bound even at an exact tie. Bounds supplied by the highest
    crossed and lowest uncrossed midpoint or the ends of the scale. -/
theorem midpoint (b c p : Rat) (hb : 0 < b)
    (hi : c - 1/2 ≤ p*b) (lo : p*b < c + 1/2) :
    -(1/2)/b < c/b-p ∧ c/b-p ≤ (1/2)/b := by
  have he := Rat.div_mul_cancel (a := c) (Rat.ne_of_gt hb)
  have hf := Rat.div_mul_cancel (a := -(1/2)) (Rat.ne_of_gt hb)
  have hg := Rat.div_mul_cancel (a := 1/2) (Rat.ne_of_gt hb)
  constructor
  · by_cases h : -(1/2)/b < c/b-p
    · exact h
    have := Rat.mul_nonneg (show 0 ≤ b by grind) (show 0 ≤ -(1/2)/b-(c/b-p) by grind)
    grind
  · by_cases h : c/b-p ≤ (1/2)/b
    · exact h
    have := Rat.mul_pos hb (show 0 < c/b-p-(1/2)/b by grind)
    grind

/-- Sign of the half-aligned balanced risk difference, after removing
    its strictly positive factor. n independent presentations per cue. -/
def crossover (n : Rat) := 2*n^3 - 7*n^2 - 2*n + 3

theorem loss_flip (n : Rat) (hn : 4 ≤ n) : 0 < crossover n := by
  have hp := show 0 ≤ n-4 by grind
  have hs := Rat.mul_nonneg hp hp
  have ht := Rat.mul_nonneg hs hp
  unfold crossover
  grind

theorem small_sample : crossover 1 < 0 ∧ crossover 2 < 0 ∧ crossover 3 < 0 := by
  decide +kernel

end Paula.Overlap
