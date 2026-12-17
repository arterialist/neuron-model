import Paula.Prospective

/-! Closed-form response to repeated *pairs* of local events.
    Values are measured just before the neutral read. The first pair
    starts at zero, so a fictitious preceding read leaves it unchanged.
    Conditions on the firing and receipt schedules are explicit. -/
namespace Paula.Persistence

open Paula Paula.Consistency Paula.Doublet

def update (a w x : Rat) := (1-a)*w + a*x

theorem within (a w x : Rat) (ha : 0 ≤ a ∧ a ≤ 1) (hw : 0 ≤ w ∧ w ≤ 1)
    (hx : 0 ≤ x ∧ x ≤ 1) :
    0 ≤ update a w x ∧ update a w x ≤ 1 := by
  have h := convex_comb_bounds _ x w 0 1 ha.1 ha.2 hx.1 hx.2 hw.1 hw.2
  unfold update
  grind

def run (P : NeuronParams) (w x : Rat) (dr dt : Nat → Rat) : Nat → Rat
  | 0 => w
  | n+1 => stepPlasticityWeight P (nmFactor 1 x 1) (dt n) 1 0
            (reads P (dr n) (run P w x dr dt n) 1)

def gain (a : Rat) (k : Nat) := 1 - (1-a)^k

theorem pairs (P : NeuronParams) (h : UnitHebb P)
    (w x : Rat) (hw : 0 ≤ w ∧ w ≤ 1) (hx : 0 ≤ x ∧ x ≤ 1)
    (dr dt : Nat → Rat) (hc : (1 - P.eta_post * P.rh_decay)^(1+1 : Nat) = 1 - P.eta_post)
    (hd : ∀ i, nmFactor 1 x 1 * dt i = x) (k : Nat) :
    run P w x dr dt k = update (gain P.eta_post k) w x ∧
    0 ≤ run P w x dr dt k ∧ run P w x dr dt k ≤ 1 := by
  induction k with
  | zero => simp [run, gain, update, hw]; grind
  | succ n ih =>
    rw [run, compensated P h (dr n) (dt n) _ x ih.2 hx 1 hc (hd n)]
    constructor
    · rw [ih.1]
      unfold update gain
      rw [Rat.pow_succ]
      grind
    · exact within P.eta_post _ x h.rate ih.2 hx

theorem calibrated :
    (1 - (63/1024 : Rat) * (32/63))^2 = 1 - 63/1024 ∧
    (1 - (15/64 : Rat) * (8/15))^2 = 1 - 15/64 := by grind

theorem high :
    1/2 < gain (63/1024) 16 ∧ gain (63/1024) 16 < 2/3 := by unfold gain; grind

theorem order (w x y H L : Rat) :
    update L (update H w x) y - update H (update L w x) y = (H-L)*(x-y) := by
  unfold update
  grind

def tail (w : Rat) : List (Rat × Rat) → Rat
  | [] => w
  | (a, x)::rest => tail (update a w x) rest

def remaining : List (Rat × Rat) → Rat
  | [] => 1
  | (a, _)::rest => (1-a)*remaining rest

theorem washout (w v : Rat) (items : List (Rat × Rat)) :
    tail w items - tail v items = remaining items * (w-v) := by
  induction items generalizing w v with
  | nil => simp [tail, remaining]
  | cons pair rest ih =>
    obtain ⟨a, x⟩ := pair
    rw [tail, tail, remaining, ih]
    unfold update
    grind

theorem after_cut (w x y H L : Rat) (items : List (Rat × Rat)) :
    tail (update L (update H w x) y) items - tail (update H (update L w x) y) items =
    remaining items * (H-L)*(x-y) := by
  rw [washout, order, Rat.mul_assoc]

def amplitude (eta g w y : Rat) := (1-eta)*w + eta*g*y

theorem scaled_teacher (w x y H L eta : Rat) :
    amplitude eta L (amplitude eta H w x) y - amplitude eta H (amplitude eta L w x) y =
    eta*(H-L)*((1-eta)*x-y) := by
  unfold amplitude
  grind

def risk (p q : Rat) := p*(1-q)^2 + (1-p)*q^2

theorem crossing (p H L : Rat) :
    risk p L - risk p H = (H-L)*(2*p-H-L) := by unfold risk; grind

theorem excess (p q : Rat) :
    risk p q - risk p p = (q-p)^2 := by unfold risk; grind

/-- The stationary mean need not equal the input mean. E[AY] = E[AW]
    follows by taking expectations when E[W'] = E[W]. -/
theorem covariance (ea ew ey eay eaw : Rat) (balance : ew = ew + eay - eaw) :
    ea*(ew-ey) = (eay-ea*ey) - (eaw-ea*ew) := by grind

def L : Rat := 63/1024
def H : Rat := gain L 16
def cut : Rat := 17/32

/-- Conditional on using the same credit port at each pair.
    Second read lands in opposite binary categories for opposite bits
    even if both old weights are arbitrary. A strict majority of the 16
    threshold cells uses cut = 17/32. -/
theorem recency (w v : Rat) (hw : 0 ≤ w ∧ w ≤ 1) (hv : 0 ≤ v ∧ v ≤ 1) :
    cut ≤ update L (update H w 1) 0 ∧ update H (update L v 1) 0 < cut ∧
    update L (update H w 0) 1 < cut ∧ cut ≤ update H (update L v 0) 1 := by
  unfold cut update H gain L
  grind

/-- Worst-case erasure after one burst by mandatory pairs of opposite polarity.
    The binary asymmetry is due to tie-breaking in the readout. -/
theorem boundary :
    cut ≤ (1-L)^2 * H ∧ (1-L)^3 * H < cut ∧
    1 - (1-L)^4 * H < cut ∧ cut ≤ 1 - (1-L)^5 * H := by
  unfold cut H gain L
  grind

theorem evidence (p : NeuronParams) (h : UnitHebb p) (hz : p.rh_decay = 0)
    (he : p.eta_post = 1/4) (w : Rat) (on : Bool) :
    Evidence.instruct p (1/2) w on = clamp (w + if on then 1/8 else -1/8) 0 1 := by
  rw [Prospective.selected p h hz _ _ (by grind), he]
  cases on <;> grind

theorem stages (n i : Nat) (hi : i < 16) :
    (48*n+3)+1+51 = 48*(n+1)+7 ∧
    (48*n+2)+1+48 = 48*(n+1)+3 ∧
    (48*n+4)+1+45 = 48*(n+1)+2 ∧
    (48*n+8)-(48*n+3) > 3 ∧
    48*n+6+2*i+2 ≤ 48*n+38 := by
  omega

end Paula.Persistence
