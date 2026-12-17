import Paula.Overlap

/-!
Conditional single-contact and population obligations for the interference assay.
Counts refer to reports. Arithmetic here does not assume access to an address ID.
-/
namespace Paula.Interference
open Paula Paula.Evidence Paula.Doublet

theorem timing (h D : Nat) (hh : 0 < h) (hd : D ≤ 18) :
    2 + 24*(h-1) + 23 + 1 + 1 = 24*h+3 ∧
    2+1+1+1 = (5 : Nat) ∧ D+2 < 24+3-5 := by omega

theorem sign (r x θ : Rat) (hx : 0 ≤ x ∧ x ≤ r)
    (ht : 0 < θ ∧ θ ≤ r) (y : Bool) :
    θ ≤ x + (if y then r else -r) ↔ y = true := by
  cases y <;> simp <;> grind

theorem quarter (P : NeuronParams) (hp : UnitHebb P) (hz : P.rh_decay = 0)
    (he : P.eta_post = 1/2) (x : Rat) (y : Bool) :
    instruct P (1/2) x y = clamp (x + if y then 1/4 else -1/4) 0 1 := by
  rw [Prospective.selected P hp hz _ _ (by decide +kernel) y, he]
  cases y <;> grind

def write (x v : Rat) : Nat → Rat
  | 0 => x
  | n+1 => clamp (write x v n + v) 0 1

theorem rising (x v : Rat) (n : Nat) (hx : 0 ≤ x ∧ x ≤ 1) (hv : 0 ≤ v) :
    write x v n = clamp (x + (n : Rat)*v) 0 1 := by
  induction n with
  | zero => simp [write]; unfold clamp; grind
  | succ k ih =>
    simp only [write, ih]
    have := Rat.mul_nonneg (show 0 ≤ (k : Rat) by grind) hv
    unfold clamp
    grind

theorem reflect (x v : Rat) (n : Nat) :
    write x (-v) n = 1 - write (1-x) v n := by
  induction n with
  | zero => simp [write] <;> grind
  | succ k ih =>
    simp only [write, ih]
    unfold clamp
    grind

theorem overwrite (x v : Rat) (n : Nat) (hx : 0 ≤ x ∧ x ≤ 1)
    (hv : 0 ≤ v) (hd : 1 ≤ (n : Rat)*v) :
    write x v n = 1 ∧ write x (-v) n = 0 := by
  rw [rising _ _ _ hx hv, reflect, rising _ _ _ (by grind) hv]
  unfold clamp
  grind

theorem full (x : Rat) (hx : 0 ≤ x ∧ x ≤ 1) :
    write x (1/4) 4 = 1 ∧ write x (-(1/4)) 4 = 0 :=
  overwrite _ _ _ hx (by decide +kernel) (by decide +kernel)

theorem hard (x s : Rat) (hx : 0 ≤ x ∧ x ≤ 1) (hs : 0 ≤ s ∧ s ≤ 1) :
    clamp (clamp (x-s) 0 1+s) 0 1 - clamp (clamp (x+s) 0 1-s) 0 1 =
      ratMax 0 (s-x) + ratMax 0 (x+s-1) := by
  unfold clamp ratMax
  grind

def soft (x a b : Rat) : Rat :=
    (b*x + (1-a)*(1-b*x)) - b*(x + (1-a)*(1-x))

theorem soft_gap (x a b : Rat) : soft x a b = (1-a)*(1-b) := by
  unfold soft
  grind

/-- If the contrast in units of a report is a fixed g, two rounded
    contrasts can differ by at most one. A lower equality fires. -/
theorem contrast (g x y : Rat) (a b c d : Int)
    (ha : (a : Rat) ≤ x ∧ x < (a : Rat)+1)
    (hb : (b : Rat) ≤ x+g ∧ x+g < (b : Rat)+1)
    (hc : (c : Rat) ≤ y ∧ y < (c : Rat)+1)
    (hd : (d : Rat) ≤ y+g ∧ y+g < (d : Rat)+1) :
    b-a ≤ d-c+1 ∧ d-c ≤ b-a+1 := by
  have h₁ : b-a < d-c+2 := by
    rw [← Rat.intCast_lt_intCast]
    simp only [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_ofNat]
    grind
  have h₂ : d-c < b-a+2 := by
    rw [← Rat.intCast_lt_intCast]
    simp only [Rat.intCast_sub, Rat.intCast_add, Rat.intCast_ofNat]
    grind
  omega

theorem separate :
    let gap (x : Rat) := ratMax 0 (1/2-x) + ratMax 0 (x+1/2-1)
    4*gap (1/2) = 0 ∧ 4*gap 0 = 2 ∧ 4*gap 1 = 2 := by decide +kernel

/-- b is the contribution of the one parity word surviving the suffix.
    loss is the positive shortfall rηq/2 in the last half of the bank. -/
theorem carry (base loss : Rat) (hl : 0 < loss ∧ loss < 1) (b : Bool) :
    base < base-loss+(if b then 1 else 0) ↔ b = true := by
  cases b <;> simp <;> grind

theorem tipping (u q : Rat) (hu : 3/8 ≤ u ∧ u ≤ 5/8)
    (hq : 0 < q ∧ q < 1) :
    u+(1-q)/4 < 1 ∧ 1 < 1+(1-q)/4 ∧ 1 < 1+u := by grind

theorem grid (j count : Nat) :
    2*j + 1 ≤ 2*count ↔ j < count := by omega

/-- Telescoping on any four coverage values. Each omitted edge can
    be recovered from the other three with the appropriate orientation. -/
theorem square (bottom i j top : Int) :
    top-j = i-bottom+(top-i)-(j-bottom) ∧
    i-bottom = j-bottom+(top-j)-(top-i) := by omega

theorem radius (d error erased : Nat) (h : 2*error+erased < d) :
    error < d - erased - error := by omega

/-- Proper marginal agreement forces opposite signs at adjacent words. -/
theorem flip (a b c d : Nat) (h : a+b = c+d) :
    (a : Int)-c = -((b : Int)-d) := by omega

theorem split (a b k : Nat) (h : a+b < 2^(k+1)) : a < 2^k ∨ b < 2^k := by
  rw [Nat.pow_succ] at h
  omega

/-- Two anonymous incidence multisets are represented by their multiplicity
    functions on words of exactly n bits. A deletion sums over one bit. -/
abbrev Counts := List Bool → Nat

def mass : Nat → Counts → Nat
  | 0, f => f []
  | n+1, f => mass n (fun s => f (false::s)) + mass n (fun s => f (true::s))

def sameDeletes : Nat → Counts → Counts → Prop
  | 0, _, _ => True
  | n+1, f, g =>
      (∀ s, s.length = n → f (false::s) + f (true::s) = g (false::s) + g (true::s)) ∧
      sameDeletes n (fun s => f (false::s)) (fun s => g (false::s)) ∧
      sameDeletes n (fun s => f (true::s)) (fun s => g (true::s))

/-- At a first difference every proper marginal agrees. Splitting on a
    bit produces two smaller discrepancies and doubles required mass. -/
theorem minimum (n : Nat) (f g : Counts) (w : List Bool) (hw : w.length = n)
    (h : sameDeletes n f g) (hne : f w ≠ g w) :
    2^n ≤ mass n f + mass n g := by
  induction n generalizing f g w with
  | zero =>
    cases w with
    | nil => simp only [mass, Nat.pow_zero]; omega
    | cons => simp at hw
  | succ n ih =>
    cases w with
    | nil => simp at hw
    | cons b s =>
      have len : s.length = n := by simpa using hw
      rw [sameDeletes] at h
      obtain ⟨a, l, r⟩ := h
      have eq := a s len
      have left : f (false::s) ≠ g (false::s) := by cases b <;> omega
      have right : f (true::s) ≠ g (true::s) := by cases b <;> omega
      have := ih _ _ s len l left
      have := ih _ _ s len r right
      rw [Nat.pow_succ, mass, mass]
      omega

theorem probe_bound (n r : Nat) (f g : Counts) (w : List Bool)
    (hw : w.length = n+1) (hd : sameDeletes (n+1) f g) (hne : f w ≠ g w)
    (a : mass (n+1) f = r) (b : mass (n+1) g = r) :
    2^n ≤ r := by
  have := minimum _ _ _ w hw hd hne
  rw [Nat.pow_succ] at this
  omega

end Paula.Interference
