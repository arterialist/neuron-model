import Paula.Interference

/-! Observing a calibrated low comparator under one-cue plasticity.
    This file checks the analytic implications. The finite positivity and
    event-count certificates are separate exact Python computations. -/
namespace Paula.BinaryIdentification
open Paula Paula.Interference

theorem clear (x : Rat) (hx : 0 ≤ x ∧ x ≤ 1) :
    write x (-(1/4)) 4 = 0 := (full x hx).2

def hpair (x : Rat) := write (write x (1/4) 1) (-(1/4)) 1

def first (x : Rat) := hpair (hpair (write x (-(1/4)) 4))
def middle (x : Rat) := write (write (write x (-(1/4)) 6) (1/4) 3) (-(1/4)) 2
def last (x : Rat) := hpair (hpair (write x (-(1/4)) 1))

theorem sign_word (x : Rat) (hx : 0 ≤ x ∧ x ≤ 1) :
    first x = 0 ∧ middle (first x) = 1/4 ∧ last (middle (first x)) = 0 := by
  unfold first
  rw [clear x hx]
  decide +kernel

def U (a x : Rat) := a*x+1-a
def D (b x : Rat) := b*x
def UD (a b x : Rat) := D b (U a x)
def floorTerm (a b : Rat) := (1-a)*b*(1+a*b)
def mid (a b X : Rat) := a^3*b^8*X+b^2*(1-a^3)
def tail (a b W : Rat) := a^2*b^3*W+floorTerm a b

theorem endpoints (a b x : Rat) :
    UD a b (UD a b (b^4*x)) = floorTerm a b+a^2*b^6*x ∧
    b^2 * U a (U a (U a (b^6*x))) = mid a b x ∧
    UD a b (UD a b (D b x)) = tail a b x := by
  unfold UD U D mid tail floorTerm
  simp only [Rat.pow_succ, Rat.pow_zero]
  grind

theorem bound_first (a b x : Rat) (hx : 0 ≤ x) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    floorTerm a b ≤ floorTerm a b+a^2*b^6*x := by
  have : 0 ≤ a^2*b^6*x := Rat.mul_nonneg (Rat.mul_nonneg (Rat.pow_nonneg ha) (Rat.pow_nonneg hb)) hx
  grind

def slope (a b : Rat) := 3-(11-8*a^2*b^3)*a^3*b^8-(1-b)^2
def P (a b c : Rat) := (slope a b+8)*(1+a*b)-(11-8*a^2*b^3)*b*(1+a+a^2)-c
def error (a b c X : Rat) :=
  3*X+8*tail a b (mid a b X)-11*mid a b X-(1-b)^2*X-c*(1-a)*b

theorem factor (a b c : Rat) :
    error a b c (floorTerm a b) = (1-a)*b*P a b c := by
  unfold error tail mid P floorTerm slope
  simp only [Rat.pow_succ, Rat.pow_zero]
  grind

theorem linear (a b c X Y : Rat) :
    error a b c Y = error a b c X + slope a b*(Y-X) := by
  unfold error tail mid slope
  grind

theorem per_contact (a b t c X : Rat) (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b)
    (hx : floorTerm a b ≤ X ∧ X < t)
    (hp : 0 ≤ P a b c)
    (hs : 0 ≤ slope a b ∨ 0 ≤ error a b c t) :
    (1-b)^2*X+c*(1-a)*b ≤ 3*X+8*tail a b (mid a b X)-11*mid a b X := by
  have pos : 0 ≤ error a b c X := by
    rcases hs with h|h
    · rw [linear a b c (floorTerm a b), factor]
      have hz := Rat.mul_nonneg (Rat.mul_nonneg (show 0 ≤ 1-a by grind) hb) hp
      have := Rat.mul_nonneg h (show 0 ≤ X-floorTerm a b by grind)
      grind
    · by_cases h' : 0 ≤ slope a b
      · rw [linear a b c (floorTerm a b), factor]
        have hz := Rat.mul_nonneg (Rat.mul_nonneg (show 0 ≤ 1-a by grind) hb) hp
        have := Rat.mul_nonneg h' (show 0 ≤ X-floorTerm a b by grind)
        grind
      · rw [linear a b c X] at h
        have := Rat.mul_nonneg (show 0 ≤ -slope a b by grind) (show 0 ≤ t-X by grind)
        grind
  unfold error at pos
  grind

theorem excludes (X W T θ : Rat) (low : X < θ) (high : θ ≤ W) (lastLow : T < θ)
    (bound : 11*W ≤ 3*X+8*T) : False := by grind

theorem guarded (X W T θ ρ ε : Rat)
    (low : X ≤ θ+ε) (high : θ-ε ≤ W) (lastLow : T ≤ θ+ε)
    (hr : ρ ≤ 3) (bound : 11*W ≤ (3-ρ)*X+8*T) :
    ρ*θ ≤ (22-ρ)*ε := by
  have := Rat.mul_nonneg (show 0 ≤ 3-ρ by grind) (show 0 ≤ θ+ε-X by grind)
  grind

structure Contact where
  g : Rat
  X : Rat
  W : Rat
  T : Rat

def total (f : Contact → Rat) : List Contact → Rat
  | [] => 0
  | z::zs => z.g * f z + total f zs

theorem weighted (zs : List Contact) (ρ : Rat)
    (h : ∀ z ∈ zs, 0 ≤ z.g ∧ 11*z.W ≤ (3-ρ)*z.X+8*z.T) :
    11*total Contact.W zs ≤ (3-ρ)*total Contact.X zs+8*total Contact.T zs := by
  induction zs with
  | nil => simp only [total]; grind
  | cons z zs ih =>
    have hstep := h z (by simp)
    have htail := ih (fun y hy => h y (by simp [hy]))
    have := Rat.mul_nonneg hstep.1
      (show 0 ≤ (3-ρ)*z.X+8*z.T-11*z.W by grind)
    simp only [total]
    grind

theorem robust_step (a b c X W T ρ : Rat)
    (ha : a ≤ 1) (hc : 0 ≤ c) (hx : 0 ≤ X ∧ X ≤ b)
    (hr : ρ ≤ (1-b)^2+c*(1-a))
    (h : (1-b)^2*X+c*(1-a)*b ≤ 3*X+8*T-11*W) :
    11*W ≤ (3-ρ)*X+8*T := by
  have := Rat.mul_nonneg (Rat.mul_nonneg hc (show 0 ≤ 1-a by grind))
    (show 0 ≤ b-X by grind)
  have := Rat.mul_nonneg hx.1 (show 0 ≤ (1-b)^2+c*(1-a)-ρ by grind)
  grind

def xStart (a b x : Rat) := floorTerm a b+a^2*b^6*x
def wMid (a b x : Rat) := mid a b (xStart a b x)
def tLast (a b x : Rat) := tail a b (wMid a b x)

theorem false_hit :
    xStart (1/5) 1 0/9+xStart 1 (49/50) (7/375) < 1/8 ∧
    1/8 ≤ wMid (1/5) 1 0/9+wMid 1 (49/50) (7/375) ∧
    tLast (1/5) 1 0/9+tLast 1 (49/50) (7/375) < 1/8 := by
  decide +kernel

theorem no_uniform_margin (θ ε : Rat) (he : 0 < ε) :
    θ-ε < θ ∧ θ ≤ θ+ε ∧ θ-ε < θ := by grind

theorem early (x : Rat) (hx : 0 ≤ x ∧ x ≤ 1) :
    let y := hpair (write x (-(1/4)) 4)
    write y (1/4) 1 = 1/4 ∧
    write (write (write (hpair y) (-(1/4)) 6) (1/4) 3) (-(1/4)) 1 = 1/2 ∧
    write (hpair (write (middle (hpair y)) (-(1/4)) 1)) (1/4) 1 = 1/4 := by
  rw [clear x hx]
  decide +kernel

-- A positive first-order gap permits a strict intercept for the peak.
theorem peak (X Y Z : Rat) (hl : X < Y) (hr : Z < Y) :
    ∃ C : Rat, X+C < 0 ∧ 0 < Y+C ∧ Z+C < 0 := by
  by_cases h : X ≤ Z
  · exact ⟨-(Z+Y)/2, by grind⟩
  · exact ⟨-(X+Y)/2, by grind⟩

theorem monotone_envelope (p d q e X P' Q X' P'' Q' s r : Rat)
    (hx : X ≤ X') (hp : P'' ≤ P') (hq : Q ≤ Q')
    (he : 0 ≤ e) (hd : 0 ≤ d) (hp' : 0 ≤ p) (hq' : 0 ≤ q)
    (hr : r ≤ 1)
    (hK : (d+e)*s-e-d*r*s ≤ 0) (hJ : (p+q)*s-q-p*r*s ≤ 0) :
    let Y := s*X+P'
    let Z := r*Y+Q
    let Y' := s*X'+P''
    let Z' := r*Y'+Q'
    e*(Y'-X')+d*(Y'-Z') ≤ e*(Y-X)+d*(Y-Z) ∧
    q*(Y'-X')+p*(Y'-Z') ≤ q*(Y-X)+p*(Y-Z) := by
  have coef : ∀ a b : Rat, 0 ≤ a → 0 ≤ b → 0 ≤ b+a-a*r := by
    intro a b ha hb
    have := Rat.mul_nonneg ha (show 0 ≤ 1-r by grind)
    grind
  have bound : ∀ a b : Rat, 0 ≤ a → 0 ≤ b →
      (a+b)*s-b-a*r*s ≤ 0 →
      0 ≤ ((a+b)*s-b-a*r*s)*(X-X')+(b+a-a*r)*(P'-P'')+a*(Q'-Q) := by
    intro a b ha hb hc
    have := Rat.mul_nonneg (coef a b ha hb) (show 0 ≤ P'-P'' by grind)
    have := Rat.mul_nonneg ha (show 0 ≤ Q'-Q by grind)
    have := Rat.mul_nonneg (show 0 ≤ -((a+b)*s-b-a*r*s) by grind)
      (show 0 ≤ X'-X by grind)
    grind
  have := bound d e hd he hK
  have := bound p q hp' hq' hJ
  grind

end Paula.BinaryIdentification
