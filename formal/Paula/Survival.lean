import Paula.Hierarchy

/-!
A single contact during a common continuation of bounded local updates.
Changing an earlier induction can move the state within [x,y]. The surviving
separation is the length of the part of this interval whose translated
trajectory would never cross a bound. Prefix extrema include zero. The same
continuation of increments is essential. No stochastic assumptions.
-/
namespace Paula.Survival
open Paula Paula.Hierarchy

def follow : List Rat → Rat → Rat
  | [], a => a
  | u :: us, a => follow us (box (a+u))

def low : List Rat → Rat
  | [] => 0
  | u :: us => ratMin 0 (u + low us)

def high : List Rat → Rat
  | [] => 0
  | u :: us => ratMax 0 (u + high us)

def surviving (x y lo hi : Rat) : Rat :=
  ratMax 0 (ratMin y (1/2-hi) - ratMax x (-1/2-lo))

theorem extrema (us : List Rat) : low us ≤ 0 ∧ 0 ≤ high us := by
  cases us <;> simp only [low, high, ratMin, ratMax] <;> grind

theorem bounded (x : Rat) : -1/2 ≤ box x ∧ box x ≤ 1/2 := by
  unfold box clamp
  split <;> first | grind | split <;> grind

theorem ordered (x y : Rat) (h : x ≤ y) : box x ≤ box y := by
  unfold box clamp
  repeat' split
  all_goals grind

theorem prepend (x y u lo hi : Rat) (hx : -1/2 ≤ x) (hy : y ≤ 1/2)
    (hl : lo ≤ 0) (hh : 0 ≤ hi) :
    surviving (box (x+u)) (box (y+u)) lo hi =
    surviving x y (ratMin 0 (u+lo)) (ratMax 0 (u+hi)) := by
  have a : ratMax x (-1/2-ratMin 0 (u+lo)) = ratMax (x+u) (-1/2-lo) - u := by
    unfold ratMax ratMin
    grind
  have b : ratMin y (1/2-ratMax 0 (u+hi)) = ratMin (y+u) (1/2-hi) - u := by
    unfold ratMax ratMin
    grind
  unfold surviving
  rw [a,b]
  unfold box clamp ratMin ratMax
  grind

theorem interval (us : List Rat) (x y : Rat) (hx : -1/2 ≤ x) (hy : y ≤ 1/2) (h : x ≤ y) :
    follow us y - follow us x = surviving x y (low us) (high us) := by
  induction us generalizing x y with
  | nil =>
    simp only [follow, surviving, low, high, ratMin, ratMax]
    grind
  | cons u us ih =>
    have hb := extrema us
    have ho := ordered (x+u) (y+u) (by grind)
    simp only [follow, low, high]
    rw [ih _ _ (bounded _).1 (bounded _).2 ho]
    exact prepend x y u _ _ hx hy hb.1 hb.2

theorem capacity (us : List Rat) :
    follow us (1/2) - follow us (-1/2) = ratMax 0 (1-(high us-low us)) := by
  rw [interval us (-1/2) (1/2) (by grind) (by grind) (by grind)]
  have := extrema us
  unfold surviving ratMax ratMin
  grind

theorem width_zero (us : List Rat) :
    follow us (-1/2) = follow us (1/2) ↔ 1 ≤ high us - low us := by
  have h := capacity us
  unfold ratMax at h
  grind

theorem monotone (us : List Rat) (x y : Rat) (h : x ≤ y) :
    follow us x ≤ follow us y := by
  induction us generalizing x y with
  | nil => exact h
  | cons u us ih =>
    exact ih _ _ (ordered (x+u) (y+u) (by grind))

theorem erase (us : List Rat) :
    (∀ x y : Rat, -1/2 ≤ x → x ≤ y → y ≤ 1/2 → follow us x = follow us y) ↔
     1 ≤ high us - low us := by
  rw [← width_zero]
  constructor
  · intro h
    exact h _ _ (by grind) (by grind) (by grind)
  · intro h x y a b c
    have := monotone us _ _ a
    have := monotone us _ _ b
    have := monotone us _ _ c
    grind

theorem substitution (us : List Rat) (a p q : Rat) (h : p ≤ q) :
    follow (q::us) a - follow (p::us) a =
      surviving (box (a+p)) (box (a+q)) (low us) (high us) :=
  interval us _ _ (bounded _).1 (bounded _).2 (ordered _ _ (by grind))

-- Change one site at a time starting at the earliest observation.
-- The increment sequences may include zeros and unequal step sizes.
def exchanges : List (Rat × Rat) → Rat → Rat
  | [], _ => 0
  | (p,q)::ps, a =>
      follow (q::ps.map Prod.fst) a - follow (p::ps.map Prod.fst) a +
      exchanges ps (box (a+q))

theorem telescope (ps : List (Rat × Rat)) (a : Rat) :
    exchanges ps a = follow (ps.map Prod.snd) a - follow (ps.map Prod.fst) a := by
  induction ps generalizing a with
  | nil => simp [follow, exchanges]; grind
  | cons head ps ih =>
    rcases head with ⟨p,q⟩
    simp only [exchanges, List.map_cons, follow, ih]
    grind

end Paula.Survival
