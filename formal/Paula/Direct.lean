import Std

/-!
Conditional reduction for non-plastic, unmodulated cells with one-tick
cooldown and tau = 1. Potentials below are the actual rounded products
scaled to units of 2^-16. The bounds are on integer numerators. Interpreting
this bound as exact binary64 addition and validating the schedule are separate
obligations, outside this specification.
-/
namespace Paula.Direct

def small (x : Int) := -68719476736 ≤ x ∧ x ≤ 68719476736

theorem bound (xs : List Int) (h : ∀ x ∈ xs, small x) :
    -(68719476736 * (xs.length : Int)) ≤ xs.sum ∧
    xs.sum ≤ 68719476736 * (xs.length : Int) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hx := h x (by simp)
    have hu := ih (by intro y hy; exact h y (by simp [hy]))
    simp only [List.sum_cons, List.length_cons, Int.natCast_add, Int.natCast_one]
    unfold small at hx
    omega

/-- Previous voltage is clamped to ±1000. Every partial sum has the same bound. -/
theorem exact_range (xs : List Int) (h : ∀ x ∈ xs, small x)
    (n : xs.length < 4096) (s : Int) (hs : -65536000 ≤ s ∧ s ≤ 65536000) :
    -281474976710656 ≤ xs.sum - s ∧ xs.sum - s ≤ 281474976710656 := by
  have := bound xs h
  omega

def clamp (x : Int) := min 65536000 (max (-65536000) x)

/-- A permutation of the same multiset of scheduled potentials is sufficient.
    The resulting voltage after a spike resets in both encodings. -/
theorem immediate (xs ys : List Int) (h : xs.Perm ys) (s : Int) :
    clamp (s + (-s + xs.sum)) = clamp ys.sum := by
  have hsum : xs.sum = ys.sum := by
    induction h with
    | nil => rfl
    | cons x _ ih => simp [ih]
    | swap x y l => simp only [List.sum_cons]; omega
    | trans _ _ ha hb => exact ha.trans hb
  congr 1
  omega

theorem positive (x : Int) (θ : Rat) (h : 0 < θ) :
    θ ≤ (clamp x : Rat) ↔ θ ≤ (min 65536000 x : Int) := by
  unfold clamp
  by_cases hx : x < -65536000
  · rw [Int.max_eq_left (by omega), Int.min_eq_right (by omega), Int.min_eq_right (by omega)]
    have : (x : Rat) < 0 := by exact_mod_cast (show x < 0 by omega)
    grind
  · rw [Int.max_eq_right (by omega)]

/-- A rate series may be split at arbitrary observer boundaries. The statement
    holds for any deterministic arithmetic (including a rounded recurrence). -/
theorem rate_prefix {α : Type} (step : α → Bool → α) (start : α) (xs ys : List Bool) :
    (xs ++ ys).foldl step start = ys.foldl step (xs.foldl step start) :=
  List.foldl_append

end Paula.Direct
