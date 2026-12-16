import Paula.Pooling

/-!
The observer uses the latent current sign to test an expected loss identity.
It never feeds it to the circuit. Every identity here is on rational numbers.
The theorem about horizons fixes predictions, origins and weights.
-/
namespace Paula.Timing

def carry : Rat := 71/72

/-- Binary latent sign's conditional expectation under a flip with hazard 1/144. -/
def transition (s : Rat) := (143/144)*s + (1/144)*(-s)

def state (s : Rat) : Nat → Rat
  | 0 => s
  | h+1 => transition (state s h)

theorem decay (s : Rat) (h : Nat) : state s h = carry^h * s := by
  induction h with
  | zero => simp [state]
  | succ h ih =>
    rw [state, ih, Rat.pow_succ]
    unfold transition carry
    grind

def probability (s a : Rat) := 1/2 + 2/5*s*a

def brier (p q : Rat) := p*(1-q)^2 + (1-p)*q^2

def u (b a : Rat) := (b-a)*(b+a-1)
def z (b a s : Rat) := (b-a)*s

def expected (intercept slope attenuation : Rat) :=
  intercept - 4/5 * attenuation * slope

theorem contrast (b a s r : Rat) :
    brier (probability s r) b - brier (probability s r) a =
    expected (u b a) (z b a s) r := by
  unfold brier probability expected u z
  grind

theorem realized (b a s r y : Rat) :
    (b-y)^2 - (a-y)^2 - expected (u b a) (z b a s) r =
    2*(b-a)*(probability s r-y) := by
  unfold probability expected u z
  grind

theorem add (u₁ v₁ u₂ v₂ r : Rat) :
    expected (u₁+u₂) (v₁+v₂) r = expected u₁ v₁ r + expected u₂ v₂ r := by
  unfold expected
  grind

theorem interpolate (u v x y w : Rat) :
    expected u v (w*x + (1-w)*y) =
    w*expected u v x + (1-w)*expected u v y := by
  unfold expected
  grind

theorem at_most_one (intercept slope x y : Rat)
    (hx : expected intercept slope x = 0) (hy : expected intercept slope y = 0)
    (hne : x ≠ y) : slope = 0 ∧ intercept = 0 := by
  unfold expected at *
  have h : (x-y)*slope = 0 := by grind
  grind

theorem binary (b a s r : Rat) (hb : b = 0 ∨ b = 1) (ha : a = 0 ∨ a = 1) :
    expected (u b a) (z b a s) r = r * expected (u b a) (z b a s) 1 := by
  unfold expected u z
  grind

def contract (r x : Rat) := 1/2 + r * (x-1/2)

theorem contraction (b a s r : Rat) :
    brier (probability s r) (contract r b) - brier (probability s r) (contract r a) =
    r^2 * expected (u b a) (z b a s) 1 := by
  unfold brier probability contract expected u z
  grind

/-- For a donor payment j back, both signals use the same candidate date
    whenever comparison interval plus elapsed delay matches. -/
theorem same_origins (t j l₁ l₂ d₁ d₂ : Nat) (h : l₁+d₁ = l₂+d₂) :
    t - d₁ - j - l₁ = t - d₂ - j - l₂ := by
  omega

end Paula.Timing
