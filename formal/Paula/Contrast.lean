import Paula.Overlap

/-!
Finite-record identities for time-contrast contacts. No stochastic or
stationarity premise in the cancellation theorem. This proves algebra
under a delivery contract. It does not verify the Python or Rust code.
-/
namespace Paula.Contrast
open Paula Paula.Consistency Paula.Doublet

abbrev Tape := Nat → Int

def lag (x : Tape) (n r : Nat) : Int :=
  if n < r then 0 else x (n - r)

def pairs (x y : Tape) (h : Nat) : Nat → Int
  | 0 => 0
  | n+1 => pairs x y h n + x n * y (n+h)

def out (x y : Tape) (h r : Nat) : Nat → Int
  | 0 => 0
  | n+1 => out x y h r n + x n * (y (n+h) - lag y (n+h) r)

/-- At double lag, moving the delayed event to the teaching input
    compares opposite directions of the *same* transition. -/
theorem reverse (x y : Tape) (h n : Nat) :
    out x y h (2*h) n = pairs x y h n - pairs y x h (n-h) := by
  induction n with
  | zero => simp [out, pairs]
  | succ n ih =>
    rw [out, ih, pairs]
    by_cases small : n < h
    · rw [show n-h=0 by omega, show n+1-h=0 by omega]
      simp [lag, show n+h < 2*h by omega]
      omega
    · rw [show n+1-h=n-h+1 by omega, pairs]
      simp only [lag, ite_eq_right (show ¬n+h < 2*h by omega),
        show n+h-2*h=n-h by omega, show n-h+h=n by omega]
      grind

def edge (x y : Tape) (h n : Nat) := pairs x y h n - pairs x y h (n-h)

theorem skew (x y : Tape) (h n : Nat) :
    out x y h (2*h) n - edge x y h n =
      -(out y x h (2*h) n - edge y x h n) := by
  rw [reverse, reverse]
  unfold edge
  omega

theorem diagonal (x : Tape) (h n : Nat) :
    out x x h (2*h) n = edge x x h n := reverse x x h n

def Binary (x : Tape) := ∀ i, x i = 0 ∨ x i = 1

theorem growth (x y : Tape) (h a k : Nat) (hx : Binary x) (hy : Binary y) :
    0 ≤ pairs x y h (a+k) - pairs x y h a ∧
    pairs x y h (a+k) - pairs x y h a ≤ (k : Int) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [← Nat.add_assoc, pairs]
    rcases hx (a+k) with h₁ | h₁ <;> rcases hy (a+k+h) with h₂ | h₂ <;>
      rw [h₁, h₂] <;> omega

theorem bound (x : Tape) (h n : Nat) (hx : Binary x) :
    0 ≤ out x x h (2*h) n ∧ out x x h (2*h) n ≤ (min h n : Nat) := by
  rw [diagonal]
  unfold edge
  have hem := growth x x h (n-h) (min h n) hx hx
  rw [show n-h+min h n=n by omega] at hem
  exact hem

theorem tight (h n : Nat) :
    out (fun _ => 1) (fun _ => 1) h (2*h) n = (min h n : Nat) ∧
    out (fun _ => 0) (fun _ => 0) h (2*h) n = 0 := by
  have one (i : Nat) : pairs (fun _ => 1) (fun _ => 1) h i = (i : Int) := by
    induction i with
    | zero => simp [pairs]
    | succ k ih => simp [pairs, ih]
  have zero (i : Nat) : pairs (fun _ => 0) (fun _ => 0) h i = 0 := by
    induction i with
    | zero => simp [pairs]
    | succ k ih => simp [pairs, ih]
  simp only [reverse, one, zero]
  omega

/-- The residual count multiplying q on the cue side is the final r bits. -/
def mass (x : Tape) : Nat → Int
  | 0 => 0
  | n+1 => mass x n + x n

def change (x : Tape) (r : Nat) : Nat → Int
  | 0 => 0
  | n+1 => change x r n + x n - lag x n r

theorem telescope (x : Tape) (r n : Nat) :
    change x r n = mass x n - mass x (n-r) := by
  induction n with
  | zero => simp [mass, change]
  | succ n ih =>
    rw [change, ih, mass]
    by_cases small : n < r
    · simp [lag, small, show n-r=0 by omega, show n+1-r=0 by omega]
      omega
    · rw [show n+1-r=n-r+1 by omega, mass]
      simp only [lag, ite_eq_right small]
      omega

/-- A phase is a number of ticks after the current observation pulse.
    This verifies gaps, including after a threshold-crossing neutral read. -/
theorem clock (h : Nat) :
    h*48+3+1 = h*48+4 ∧ (38+1+1 : Nat) = 40 ∧
    (8 : Nat) < 14-4 ∧ (8 : Nat) < 24-14 ∧ (8 : Nat) < 34-24 ∧
    (8 : Nat) < 48+4-38 ∧ (48+4-(48+2) : Nat) = 2 := by omega

theorem dominate (a : Rat) (ha : -1 ≤ a ∧ a ≤ 1) :
    1/2 ≤ a+2 ∧ a-2 < 1/2 := by grind

theorem paid (P : NeuronParams) (h : UnitHebb P) (hz : P.rh_decay = 0)
    (m d u w : Rat) (hm : 0 ≤ m) (hu : 0 < u)
    (hw : 0 ≤ w+P.eta_post*m*d*u ∧ w+P.eta_post*m*d*u ≤ 1) :
    stepPlasticityWeight P (nmFactor 1 m 1) d u 0 w =
      w + P.eta_post*m*d*u := by
  have hp : nmFactor 1 m 1 = m := by unfold nmFactor ratMax; grind
  simp only [stepPlasticityWeight, h.mode, h.lo, h.hi, hz, hp, ite_eq_left hu]
  rw [clamp_of_mem] <;> grind

theorem signs (q : Rat) (y opposed : Bool) :
    (if y then 1-q else q) * (if y == opposed then -1 else 1) =
    (if opposed then -1 else 1) * ((if y then 1 else 0)-q) := by
  cases y <;> cases opposed <;> simp <;> grind

/-- In each cell p and m denote deviations from 1/2, with the fixed
    offset removed. a and b are graded *released* sensory events. -/
theorem mirror (p m a b y y' q e : Rat) (hm : p + m = 0) :
    let p' := p + e*a*(y-q) - e*b*(y'-q)
    let m' := m - e*a*(y-q) + e*b*(y'-q)
    p'+m'=0 ∧ (y=y' → p'=p+e*(a-b)*(y-q)) ∧
    (a=b → p'=p+e*a*(y-y')) := by
  dsimp
  grind

theorem read (base v q x old u e : Rat) (he : 0 < e) :
    1/2 ≤ (1/2+e*(base-q))+x*u*(e*u*v)+old*u*(-e*u*v) ↔
      q ≤ base+u^2*(x-old)*v := by
  have hp : 0 < e := he
  constructor
  · intro h
    by_cases hk : q ≤ base+u^2*(x-old)*v
    · exact hk
    have := Rat.mul_pos hp (show 0 < q-(base+u^2*(x-old)*v) by grind)
    grind
  · intro h
    have := Rat.mul_nonneg (show 0 ≤ e by grind) (show 0 ≤ base+u^2*(x-old)*v-q by grind)
    grind

theorem overlap (x x' y z q g : Rat) :
    (y-q) + g*z*((x-x')*(y-q)) = (1+g*z*(x-x'))*(y-q) := by grind

theorem local_gain (b g v : Rat) (hg : 0 ≤ g ∧ g ≤ 1) (hv : v ≤ 1) :
    g*b^2 ≤ 2*g*b*b - g^2*b^2*v := by
  have hg2 := Rat.mul_nonneg hg.1 (show 0 ≤ 1-v by grind)
  have hsq : 0 ≤ b*b := by
    by_cases h : 0 ≤ b
    · exact Rat.mul_nonneg h h
    · have hneg := show 0 ≤ -b by grind
      have := Rat.mul_nonneg hneg hneg
      grind
  have := Rat.mul_nonneg (Rat.mul_nonneg hg.1 hsq) (show 0 ≤ 1-g*v by grind)
  grind

theorem reversal (b d g v : Rat) (h : b*d < 0) (hg : 0 < g) (hv : 0 ≤ v) :
    2*g*d*b - g^2*d^2*v < 0 := by
  have h1 := Rat.mul_pos hg (show 0 < -(b*d) by grind)
  have sq : 0 ≤ g*d*(g*d) := by
    by_cases h2 : 0 ≤ g*d
    · exact Rat.mul_nonneg h2 h2
    · have hneg := show 0 ≤ -(g*d) by grind
      have := Rat.mul_nonneg hneg hneg
      grind
  have := Rat.mul_nonneg sq hv
  grind

end Paula.Contrast
